// Copyright 2018 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstdio>
#include <sstream>
#include <string>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <memory>

#include "Common/Event.h"
#include "Common/FileUtil.h"

#include "Core/Core.h"
#include "Core/HotkeyManager.h"
#include "Core/State.h"
#include "InputCommon/ControlReference/ControlReference.h"
#include "InputCommon/ControllerInterface/ControllerInterface.h"
#include "Core/System.h"
#include "DolphinNoGUI/Platform.h"

namespace
{
class PlatformHeadless final : public Platform
{
public:
  void SetTitle(const std::string& title) override;
  void MainLoop() override;

  WindowSystemInfo GetWindowSystemInfo() const override;
};

void PlatformHeadless::SetTitle(const std::string& title)
{
  std::fprintf(stdout, "%s\n", title.c_str());
}

static int s_control_fd = -1;
static int s_ack_fd = -1;
static std::string s_control_buffer;

static void OpenControlPipes()
{
  const std::string user_dir = File::GetUserPath(D_USER_IDX);
  if (s_control_fd < 0)
    s_control_fd = open((user_dir + "bsl_control").c_str(), O_RDONLY | O_NONBLOCK);
  // Only succeeds once the client has opened the read end.
  if (s_ack_fd < 0)
    s_ack_fd = open((user_dir + "bsl_ack").c_str(), O_WRONLY | O_NONBLOCK);
}

static void SendAck(const std::string& reply)
{
  OpenControlPipes();
  if (s_ack_fd < 0)
    return;
  const std::string line = reply + "\n";
  if (write(s_ack_fd, line.data(), line.size()) < 0)
  {
    // client went away; try to reopen next time
    close(s_ack_fd);
    s_ack_fd = -1;
  }
}

static bool WaitUntilPaused(Core::System& system, double timeout_seconds)
{
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::duration<double>(timeout_seconds);
  while (Core::GetState(system) != Core::State::Paused)
  {
    if (std::chrono::steady_clock::now() > deadline)
      return false;
    Core::HostDispatchJobs(system);
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return true;
}

// State::Load / Save are queued as jobs on the CPU thread and return right away.
// Queue one more job behind them and wait for it, so we only reply once done.
static bool WaitForCPUThreadJobs(Core::System& system, double timeout_seconds)
{
  auto done = std::make_shared<Common::Event>();
  Core::RunOnCPUThread(system, [done] { done->Set(); });
  return done->WaitFor(std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::duration<double>(timeout_seconds)));
}

// Pausing (or loading a state saved while running) can stop mid-frame. One
// frame step lands us on a frame boundary, so every later STEP n is exactly n frames.
static bool AlignToFrame(Core::System& system)
{
  Core::DoFrameStep(system);
  return WaitUntilPaused(system, 5.0);
}

static std::string RunControlCommand(Core::System& system, const std::string& line)
{
  std::istringstream words(line);
  std::string command;
  int number = 1;
  words >> command >> number;

  if (command == "PAUSE")
  {
    Core::SetState(system, Core::State::Paused);
    if (!WaitUntilPaused(system, 5.0))
      return "ERR pause timed out";
    return AlignToFrame(system) ? "OK" : "ERR frame step timed out";
  }
  if (command == "RUN")
  {
    Core::SetState(system, Core::State::Running);
    return "OK";
  }
  if (command == "STEP" || command == "FRAME")
  {
    if (Core::GetState(system) != Core::State::Paused)
      return "ERR not paused";
    if (number < 1)
      return "ERR invalid frame count";
    if (command == "FRAME" && number < 2)
      return "ERR FRAME requires at least two frames";
    // Read any controller commands the client sent before this STEP, so they
    // apply to the frames we're about to run.
    g_controller_interface.UpdateInput();
    for (int frame = 0; frame < number; frame++)
    {
      // The next frame boundary flushes the GPU readback. The image therefore
      // precedes the final stepped frame; PNG encoding is asynchronous.
      if (command == "FRAME" && frame == number - 2)
        Core::SaveScreenShot("bsl_frame");
      Core::DoFrameStep(system);
      if (!WaitUntilPaused(system, 5.0))
        return "ERR frame step timed out";
    }
    return "OK";
  }
  if (command == "LOAD")
  {
    if (Core::GetState(system) != Core::State::Paused)
      return "ERR not paused";
    State::Load(system, number);
    if (!WaitForCPUThreadJobs(system, 10.0))
      return "ERR load timed out";
    return AlignToFrame(system) ? "OK" : "ERR frame step timed out";
  }
  if (command == "SAVE")
  {
    State::Save(system, number);
    return WaitForCPUThreadJobs(system, 10.0) ? "OK" : "ERR save timed out";
  }
  return "ERR unknown command: " + line;
}

// Handle every complete command line waiting in bsl_control.
static void ProcessControlPipe(Core::System& system)
{
  OpenControlPipes();
  if (s_control_fd < 0)
    return;

  char buffer[256];
  ssize_t bytes_read = read(s_control_fd, buffer, sizeof(buffer));
  while (bytes_read > 0)
  {
    s_control_buffer.append(buffer, bytes_read);
    bytes_read = read(s_control_fd, buffer, sizeof(buffer));
  }

  std::size_t newline = s_control_buffer.find('\n');
  while (newline != std::string::npos)
  {
    const std::string line = s_control_buffer.substr(0, newline);
    s_control_buffer.erase(0, newline + 1);
    if (!line.empty())
      SendAck(RunControlCommand(system, line));
    newline = s_control_buffer.find('\n');
  }
}

// Sleep up to `milliseconds`, but wake up early if a control command arrives.
static void WaitForControlOrTimeout(int milliseconds)
{
  if (s_control_fd < 0)
  {
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
    return;
  }
  pollfd control{s_control_fd, POLLIN, 0};
  const int ready = poll(&control, 1, milliseconds);
  // A FIFO whose writer closed reports POLLHUP forever; don't spin on it.
  if (ready > 0 && !(control.revents & POLLIN))
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

static void PollHotkeys(Core::System& system)
{
  g_controller_interface.SetCurrentInputChannel(ciface::InputChannel::Host);
  g_controller_interface.UpdateInput();
  ControlReference::SetInputGate(true);
  HotkeyManagerEmu::GetStatus(false);
  // Load / save state go through the control pipe (LOAD k / SAVE k) instead.
  if (HotkeyManagerEmu::IsPressed(HK_SCREENSHOT, false))
    Core::SaveScreenShot();
}

void PlatformHeadless::MainLoop()
{
  HotkeyManagerEmu::Enable(true);
  while (m_running.IsSet())
  {
    UpdateRunningFlag();
    Core::System& system = Core::System::GetInstance();
    Core::HostDispatchJobs(system);

    const Core::State state = Core::GetState(system);
    if (state == Core::State::Running || state == Core::State::Paused)
    {
      PollHotkeys(system);
      ProcessControlPipe(system);
    }
    WaitForControlOrTimeout(5);
  }
} 

WindowSystemInfo PlatformHeadless::GetWindowSystemInfo() const
{
  WindowSystemInfo wsi;
  wsi.type = WindowSystemType::Headless;
  wsi.display_connection = nullptr;
  wsi.render_window = nullptr;
  wsi.render_surface = nullptr;
  return wsi;
}

}  // namespace

std::unique_ptr<Platform> Platform::CreateHeadlessPlatform()
{
  return std::make_unique<PlatformHeadless>();
}
