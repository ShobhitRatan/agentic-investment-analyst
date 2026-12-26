# Runs the daily paper-trading job at 18:30 local time (after both markets close, US Eastern).
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1            # create or update
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1 -Remove    # delete
#   ... -Start 2026-12-28                                                          # first day it may run
param([string]$Time = "18:30", [string]$Start, [switch]$Remove)
$name = "InvestAgentDaily"
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "removed $name"; exit }
$backend = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\invest-agent-313\pythonw.exe"  # no console window
$action = New-ScheduledTaskAction -Execute $python -Argument "-m app.paper.daily" -WorkingDirectory $backend
# Never start in the past: Windows would treat that run as missed and start the job right away.
$first = if ($Start) { [datetime]"$Start $Time" } else { [datetime]"$((Get-Date).ToString('yyyy-MM-dd')) $Time" }
if ($first -le (Get-Date)) { $first = [datetime]"$((Get-Date).AddDays(1).ToString('yyyy-MM-dd')) $Time" }
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $first
# StartWhenAvailable: if the computer was off or asleep, run at the next opportunity.
# Runs on mains power only (Windows default) and never twice at once.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4) -Priority 7
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force `
  -Description "Paper trading, news archive and monthly retraining for the investment agent" | Out-Null
Get-ScheduledTask -TaskName $name | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
