# Start, stop or check the project's codespace from Windows, using your own GitHub CLI login.
#   .\.devcontainer\codespace.ps1 start    # start it, wait for the app, make the link public
#   .\.devcontainer\codespace.ps1 stop     # stop it (stops using free hours)
#   .\.devcontainer\codespace.ps1 status   # state, link visibility and whether the app answers
# GitHub resets a port to private on every restart, so "start" sets it public again.
param(
    [Parameter(Mandatory = $true)][ValidateSet("start", "stop", "status")][string]$Action,
    [string]$Codespace = ""
)
$ErrorActionPreference = "Stop"
$gh = "C:\Program Files\GitHub CLI\gh.exe"
if (-not (Test-Path $gh)) { $gh = "gh" }

if (-not $Codespace) {
    $Codespace = & $gh codespace list --repo mohammedswar04/osint-forensics-mas --json name --jq '.[0].name'
    if (-not $Codespace) { throw "No codespace found for mohammedswar04/osint-forensics-mas." }
}
$url = "https://$Codespace-8501.app.github.dev"

function Get-Health {
    try { return (Invoke-WebRequest -Uri "$url/method" -TimeoutSec 15 -MaximumRedirection 0 -UseBasicParsing).StatusCode }
    catch { if ($_.Exception.Response) { return [int]$_.Exception.Response.StatusCode } else { return 0 } }
}

switch ($Action) {
    "stop" {
        & $gh codespace stop -c $Codespace
        if ($LASTEXITCODE -ne 0) { throw "gh could not stop the codespace." }
        Write-Host "Stopped $Codespace."
    }
    "status" {
        # JSON is parsed here rather than with --jq: Windows PowerShell 5 strips the double
        # quotes inside jq filters when passing them to native programs.
        $state = (& $gh codespace view -c $Codespace --json state | ConvertFrom-Json).state
        Write-Host "state: $state"
        if ($state -eq "Available") {
            foreach ($port in (& $gh codespace ports -c $Codespace --json sourcePort,visibility | ConvertFrom-Json)) {
                Write-Host "port $($port.sourcePort): $($port.visibility)"
            }
        }
        Write-Host "app health: $(Get-Health)  ($url)"
    }
    "start" {
        Write-Host "Starting $Codespace (the app launches itself; this takes 1-4 minutes)..."
        & $gh codespace ssh -c $Codespace -- true | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "gh could not start the codespace." }
        & $gh codespace ports visibility 8501:public -c $Codespace | Out-Null
        for ($i = 0; $i -lt 60; $i++) {
            if ((Get-Health) -eq 200) { Write-Host "Ready: $url"; return }
            Start-Sleep -Seconds 5
        }
        Write-Warning "The app did not answer yet. Check with: .\.devcontainer\codespace.ps1 status"
        exit 1
    }
}
