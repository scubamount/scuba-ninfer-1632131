param(
    [ValidateSet('Start','Stop','Status','Unload','Load','RegisterOmO','Monitor')][string]$Operation='Status',
    [string]$Profile='',
    [string]$Model='',
    [string]$Python='python'
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$root=$PSScriptRoot
$config=Join-Path $root 'config\provider.json'
if ($Operation -eq 'Monitor') {
    $shell=Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    & $shell -NoProfile -STA -File (Join-Path $root 'Monitor.ps1') -Python $Python
    if ($LASTEXITCODE -ne 0) { throw 'Native monitor exited with an error.' }
    return
}
$pythonPath=(Get-Command $Python -ErrorAction Stop).Source
$arguments=@('-m','local_provider','--config',$config)
if ($Profile) { $arguments+=@('--profile',$Profile) }
$verbs=@{Stop='stop';Status='status';Unload='unload';Load='load';RegisterOmO='register-omo'}
if ($Operation -eq 'Load') {
    if (-not $Model) { throw 'Load requires -Model with an exact catalog alias.' }
    $arguments+=@('--model',$Model)
} elseif ($Model) { throw '-Model is only valid with Load.' }
Push-Location $root
try {
    if ($Operation -ne 'Start') {
        & $pythonPath @arguments $verbs[$Operation]
        if ($LASTEXITCODE -ne 0) { throw 'Provider operation failed.' }
        return
    }
    $settings=Get-Content -Raw -LiteralPath $config | ConvertFrom-Json
    $existing=@(Get-NetTCPConnection -State Listen -LocalPort $settings.port -ErrorAction SilentlyContinue)
    if ($existing.Count) {
        & $pythonPath @arguments status
        if ($LASTEXITCODE -ne 0) { throw 'Port occupied by an unexpected listener; nothing stopped.' }
        return
    }
    $state=Join-Path $root 'state'
    New-Item -ItemType Directory -Force -Path $state | Out-Null
    $log=Join-Path $state ('listener-'+[Guid]::NewGuid().ToString('N')+'.log')
    # WMI launches a manual process outside the invoking SSH/terminal job.
    # No scheduled task, service, startup item, credentials or driver changes.
    $tokens=@($pythonPath)+$arguments+@('serve')
    foreach ($token in $tokens+@($root,$log)) {
        if ($token -match '["%\r\n]') { throw 'Quotes, percent signs and newlines are unsupported in launcher paths.' }
    }
    $quoted=($tokens | ForEach-Object {'"'+$_+'"'}) -join ' '
    $line='cmd.exe /d /s /v:off /c "'+$quoted+' >>"'+$log+'" 2>&1"'
    $created=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line;CurrentDirectory=$root}
    if ($created.ReturnValue -ne 0) { throw ('Manual process creation failed: '+$created.ReturnValue) }
    $deadline=[DateTime]::UtcNow.AddSeconds(15)
    do {
        Start-Sleep -Milliseconds 250
        try { $status=Invoke-RestMethod -Uri ('http://127.0.0.1:'+$settings.port+'/status') -TimeoutSec 1 } catch { $status=$null }
        if ($status) {
            & $pythonPath @arguments status
            if ($LASTEXITCODE -ne 0) { throw 'Listener identity verification failed; inspect launcher log.' }
            return
        }
    } while ([DateTime]::UtcNow -lt $deadline)
    throw ('Listener failed readiness; no unrelated process stopped. Log: '+$log)
} finally { Pop-Location }
