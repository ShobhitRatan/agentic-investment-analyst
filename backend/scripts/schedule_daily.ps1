# Runs the daily paper-trading job at 18:30 local time (after both markets close, US Eastern).
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1            # create or update
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1 -Remove    # delete
param([string]$Time = "18:30", [switch]$Remove)
$name = "InvestAgentDaily"
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "removed $name"; exit }
$backend = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\invest-agent\pythonw.exe"  # no console window
$action = New-ScheduledTaskAction -Execute $python -Argument "-m app.paper.daily" -WorkingDirectory $backend
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $Time
# StartWhenAvailable: if the computer was off or asleep, run at the next opportunity.
# Runs on mains power only (Windows default) and never twice at once.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4) -Priority 7
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force `
  -Description "Paper trading, news archive and monthly retraining for the investment agent" | Out-Null
Get-ScheduledTask -TaskName $name | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
