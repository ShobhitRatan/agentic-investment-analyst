# Runs the daily paper-trading job at 18:30 local time (after both markets close, US Eastern).
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1            # create or update
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1 -Remove    # delete
#   ... -Start 2026-12-28                                                          # first day it may run
param([string]$Time = "18:30", [string]$Start, [switch]$Remove)
$name = "InvestAgentDaily"
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "removed $name"; exit }
$backend = Split-Path -Parent $PSScriptRoot
# Without this setting the job would save to a local file that the live site never sees.
if (-not (Select-String -Path "$backend\.env" -Pattern '^PAPER_DATABASE_URL="?postgres' -Quiet -ErrorAction SilentlyContinue)) {
  throw "PAPER_DATABASE_URL is not set in $backend\.env"
}
$python = "$env:USERPROFILE\miniconda3\envs\invest-agent-313\pythonw.exe"  # no console window
if (-not (Test-Path $python)) { throw "Python not found: $python. Run: conda env create -f environment.yml" }
$action = New-ScheduledTaskAction -Execute $python -Argument "-m app.paper.daily --skip-if-done" -WorkingDirectory $backend
# Never start in the past: Windows would treat that run as missed and start the job right away.
$first = if ($Start) { [datetime]"$Start $Time" } else { [datetime]"$((Get-Date).ToString('yyyy-MM-dd')) $Time" }
if ($first -le (Get-Date)) { $first = [datetime]"$((Get-Date).AddDays(1).ToString('yyyy-MM-dd')) $Time" }
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $first
# StartWhenAvailable: if the computer was off or asleep, run at the next opportunity.
# WakeToRun: wake a sleeping computer. Also runs on battery, and never twice at once.
# The Mac (schedule_daily.sh, 20:30) fills in for days this computer misses. Only this one retrains.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4) -Priority 7
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force `
  -Description "Paper trading, news archive and monthly retraining for the investment agent" | Out-Null
Get-ScheduledTask -TaskName $name | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
