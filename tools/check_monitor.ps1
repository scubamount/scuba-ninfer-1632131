# Windows syntax, real WPF controls and production-handler fixture acceptance.
# No real HTTP calls, subprocesses, inference, or provider state writes.
# powershell.exe -NoProfile -STA -File .\tools\check_monitor.ps1
# Optional actual WPF render: append -RenderPath C:\path\monitor-shell.png
[CmdletBinding()]
param([string]$RenderPath = '')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$monitor = Join-Path (Split-Path $PSScriptRoot -Parent) 'Monitor.ps1'
$tokens = $null
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($monitor, [ref]$tokens, [ref]$errors)
if ($errors.Count -gt 0) {
    $errors | ForEach-Object { Write-Error ($_.Message + ' at ' + $_.Extent.StartLineNumber) -ErrorAction Continue }
    throw 'Monitor PowerShell parse failed.'
}
Write-Output 'PASS: native PowerShell parser (syntax only).'
$providerTokens = $null
$providerErrors = $null
$null = [Management.Automation.Language.Parser]::ParseFile((Join-Path (Split-Path $PSScriptRoot -Parent) 'Provider.ps1'), [ref]$providerTokens, [ref]$providerErrors)
if ($providerErrors.Count -gt 0) { throw 'Provider PowerShell parse failed.' }
Write-Output 'PASS: Provider.ps1 native parser (syntax only).'
if ($env:OS -ne 'Windows_NT' -or [Threading.Thread]::CurrentThread.ApartmentState -ne 'STA') {
    throw 'WPF shell loading requires Windows and -STA; GUI acceptance has not run.'
}
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase
$xamlNode = $ast.Find({
    param($node)
    $node -is [Management.Automation.Language.StringConstantExpressionAst] -and $node.Value.StartsWith('<Window xmlns=')
}, $true)
if ($null -eq $xamlNode) { throw 'Monitor XAML literal was not found.' }
$window = $null
try {
    $xmlReader = [Xml.XmlReader]::Create((New-Object IO.StringReader($xamlNode.Value)))
    try { $window = [Windows.Markup.XamlReader]::Load($xmlReader) } finally { $xmlReader.Dispose() }
    if ($null -eq [Management.Automation.Runspaces.RunspacePool].GetMethod('BeginClose')) { throw 'Native asynchronous runspace cleanup API unavailable.' }
    if ($window.Title -ne 'Local Inference Monitor') { throw 'Unexpected production window title.' }
    $names = @('StartButton','LoadButton','ModelSelector','SelectedModelNote','ContextInput','SaveContextButton','ContextStatus','GpuMemory','StopButton','RestartButton','UnloadButton','LogsButton','ExportButton','ExitButton','ScopeFilter','ModelFilter','PromptTokens','CachedTokens','PrefillTokens','GeneratedTokens','ReasoningTokens','RequestCounts','PrefillRate','DecodeRate','Ttft','RecentTable','ListenerState','ModelState','OperationNote')
    foreach ($name in $names) {
        $control = $window.FindName($name)
        if ($null -eq $control) { throw ('Missing control: ' + $name) }
        if ([Windows.Automation.AutomationProperties]::GetAutomationId($control) -ne $name) { throw ('Missing automation ID: ' + $name) }
    }
    Write-Output ('PASS: WPF XamlReader loaded the real shell and asserted ' + $names.Count + ' controls/automation IDs.')
    if ($RenderPath) {
        $area = [Windows.SystemParameters]::WorkArea
        $window.Width = [Math]::Min(1100, $area.Width)
        $window.Height = [Math]::Min(920, $area.Height)
        $window.ShowActivated = $false
        $window.ShowInTaskbar = $false
        $window.Show()
        $window.UpdateLayout()
        $window.Dispatcher.Invoke([Action]{}, [Windows.Threading.DispatcherPriority]::Render)
        $bitmap = New-Object Windows.Media.Imaging.RenderTargetBitmap ([int][Math]::Ceiling($window.ActualWidth)), ([int][Math]::Ceiling($window.ActualHeight)), 96, 96, ([Windows.Media.PixelFormats]::Pbgra32)
        $bitmap.Render($window)
        $encoder = New-Object Windows.Media.Imaging.PngBitmapEncoder
        $encoder.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bitmap))
        $stream = [IO.File]::Create([IO.Path]::GetFullPath($RenderPath))
        try { $encoder.Save($stream) } finally { $stream.Dispose() }
        Write-Output ('PASS: actual static WPF shell rendered to ' + [IO.Path]::GetFullPath($RenderPath))
    }
    $offlineNode = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Is-Refused' }, $true)
    if ($null -eq $offlineNode) { throw 'Missing production offline predicate.' }
    . ([ScriptBlock]::Create($offlineNode.Extent.Text))
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    try {
        $listener.Start()
        $base = 'http://127.0.0.1:' + $listener.LocalEndpoint.Port
        $exception = [Net.WebException]::new('Synthetic timeout fixture', [Net.WebExceptionStatus]::Timeout)
        $record = [Management.Automation.ErrorRecord]::new($exception, 'fixture', [Management.Automation.ErrorCategory]::OperationTimeout, $null)
        if (Is-Refused $record) { throw 'Timeout with a listening process must not permit Start.' }
        $listener.Stop()
        if (-not (Is-Refused $record)) { throw 'Closed Windows loopback timeout was not recognized using OS listener proof.' }
        Write-Output 'PASS: actual offline predicate rejects occupied-port timeout and recognizes OS-proven closed port.'
    } finally { $listener.Stop() }
    $finishNode = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Finish-Work' }, $true)
    . ([ScriptBlock]::Create($finishNode.Extent.Text))
    $proxy = [pscustomobject]@{HadErrors=$true;Streams=[pscustomobject]@{Error=@()};Disposed=$false}
    $proxy | Add-Member ScriptMethod EndInvoke { param($handle) [pscustomobject]@{Kind='ActionOK';Note='Synthetic completed control'} }
    $proxy | Add-Member ScriptMethod Dispose { $this.Disposed=$true }
    $outcome = Finish-Work ([pscustomobject]@{PowerShell=$proxy;Handle=$null})
    if ($outcome.Kind -ne 'ActionOK' -or -not $proxy.Disposed) { throw 'Caught transport history masked a successful control result.' }
    Write-Output 'PASS: completed control classification uses returned outcome and actual error stream.'
    # Exercise the production picker/button/render functions against actual WPF
    # controls and synthetic status. No listener, subprocess or model is started.
    foreach ($functionName in @('Get-Field','Show-Value','Show-Text','Get-ControlEntry','Update-ContextEditor','Get-ContextInput','Update-ControlModels','Render-Gpu','Update-Buttons','Begin-Control')) {
        $definition = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $functionName }, $true)
        if ($null -eq $definition) { throw ('Missing function: ' + $functionName) }
        . ([ScriptBlock]::Create($definition.Extent.Text))
    }
    $script:UI = @{}
    foreach ($name in $names) { $script:UI[$name] = $window.FindName($name) }
    $script:Unknown = [string][char]0x2014
    $script:CatalogSignature = ''
    $script:ContextModel = ''
    $script:ContextExpected = $null
    $script:ContextDirty = $false
    $script:UpdatingContext = $false
    $script:UpdatingModels = $false
    $script:ActionJob = $null
    $script:ExportJob = $null
    $script:LastMetrics = $null
    $script:LastGood = [DateTime]::UtcNow
    $script:CanControl = $true
    $script:PollState = 'Verified'
    $script:OperationNote = 'Synthetic fixture'
    $entry = [pscustomobject]@{id='fixture-model';name='A long fixture model label that must wrap safely';engine='ninfer';context_size=131072;runtime_context_size=$null;context_editable=$true;context_min=512;context_max=262144;context_qualification='profile-defined';retry_after_seconds=0}
    $other = [pscustomobject]@{id='other-model';name='Read-only fixture';engine='llama';context_size=8192;runtime_context_size=8192;context_editable=$false;context_min=512;context_max=32768;context_qualification='profile-defined';retry_after_seconds=0}
    $script:LastStatus = [pscustomobject]@{service='local-inference-provider';repo_id='fixture-repo';controller_pid=123;state='unloaded';model='fixture-model';catalog=@($entry,$other);active_requests=0;queued_requests=0;qualification_run=$null;control_operation=$null}
    # Bind the actual production event statements, not copies of their bodies.
    foreach ($prefix in @('$script:UI.SaveContextButton.Add_Click(', '$script:UI.ContextInput.Add_TextChanged(', '$script:UI.ModelSelector.Add_SelectionChanged(')) {
        $statement = @($ast.EndBlock.Statements | Where-Object { $_.Extent.Text.StartsWith($prefix) })
        if ($statement.Count -ne 1) { throw ('Missing/ambiguous production event binding: ' + $prefix) }
        . ([ScriptBlock]::Create($statement[0].Extent.Text))
    }
    $script:FixtureWork = New-Object Collections.Generic.List[object]
    $script:FixtureStartFailure = $false
    function Start-Work([string]$kind, [string]$operation = '', $payload = $null, [string]$destination = '', [string]$format = '') {
        if ($script:FixtureStartFailure) { throw 'Synthetic worker-start failure' }
        $script:FixtureWork.Add([pscustomobject]@{Kind=$kind;Operation=$operation;Payload=$payload})
        return [pscustomobject]@{Fixture=$true}
    }
    Update-ControlModels
    Update-Buttons
    if ($script:UI.ModelSelector.SelectedValue -cne 'fixture-model' -or -not $script:UI.LoadButton.IsEnabled) { throw 'Verified catalog did not permit explicit Load.' }
    Render-Gpu $null
    if (-not $script:UI.GpuMemory.Text.Contains($script:Unknown) -or -not $script:UI.LoadButton.IsEnabled) { throw 'Optional telemetry blocked controls or substituted zero.' }
    $entry.retry_after_seconds = 30
    Update-Buttons
    if ($script:UI.LoadButton.IsEnabled -or -not $script:UI.SelectedModelNote.Text.Contains('Cooldown')) { throw 'Selected-model cooldown did not block Load.' }
    $entry.retry_after_seconds = 0
    $script:LastStatus.active_requests = 1
    Update-Buttons
    foreach ($name in @('LoadButton','UnloadButton','StopButton','RestartButton')) { if ($script:UI[$name].IsEnabled) { throw ('Busy controller enabled ' + $name) } }
    $script:LastStatus.active_requests = 0
    $script:LastStatus.qualification_run = 'fixture-run'
    Update-Buttons
    if ($script:UI.LoadButton.IsEnabled) { throw 'Qualification did not block Load.' }
    $script:LastStatus.qualification_run = $null
    $script:UI.ContextInput.Text = '171000'
    Update-Buttons
    if (-not $script:UI.SaveContextButton.IsEnabled -or -not $script:ContextDirty) { throw 'Valid exact context draft did not enable Save.' }
    $entry.context_size = 140000
    Update-Buttons
    if ($script:UI.ContextInput.Text -cne '171000' -or $script:ContextExpected -ne 131072) { throw 'Poll overwrote the draft or its optimistic-concurrency baseline.' }
    $entry.context_size = 131072
    foreach ($invalid in @('', '1.71e5', '171000.0', '171,000', ' 171000', '+171000', '-1', '511', '262145', '2147483648')) {
        $script:UI.ContextInput.Text = $invalid
        Update-Buttons
        $script:UI.SaveContextButton.RaiseEvent([Windows.RoutedEventArgs]::new([Windows.Controls.Button]::ClickEvent))
        if ($script:UI.SaveContextButton.IsEnabled -or $script:FixtureWork.Count -ne 0) { throw ('Invalid integer reached worker: ' + $invalid) }
    }
    $script:UI.ContextInput.Text = '171000'
    foreach ($busyKind in @('active','queued','loading','unloading','control','qualification','action','stale')) {
        switch ($busyKind) {
            'active' { $script:LastStatus.active_requests = 1 }
            'queued' { $script:LastStatus.queued_requests = 1 }
            'loading' { $script:LastStatus.state = 'loading' }
            'unloading' { $script:LastStatus.state = 'unloading' }
            'control' { $script:LastStatus.control_operation = 'unload' }
            'qualification' { $script:LastStatus.qualification_run = 'fixture-run' }
            'action' { $script:ActionJob = [pscustomobject]@{Fixture=$true} }
            'stale' { $script:LastGood = [DateTime]::UtcNow.AddSeconds(-20) }
        }
        Update-Buttons
        $script:UI.SaveContextButton.RaiseEvent([Windows.RoutedEventArgs]::new([Windows.Controls.Button]::ClickEvent))
        if ($script:UI.SaveContextButton.IsEnabled -or $script:FixtureWork.Count -ne 0) { throw ('Blocked context save reached worker: ' + $busyKind) }
        $script:LastStatus.active_requests = 0
        $script:LastStatus.queued_requests = 0
        $script:LastStatus.state = 'unloaded'
        $script:LastStatus.control_operation = $null
        $script:LastStatus.qualification_run = $null
        $script:ActionJob = $null
        $script:LastGood = [DateTime]::UtcNow
    }
    # Keep the SelectedValue setter: legacy WPF raises SelectionChanged before
    # committing that DP. A manual Update-Buttons here would hide the regression.
    $script:UI.ModelSelector.SelectedValue = 'other-model'
    if ($script:UI.ContextInput.Text -cne '8192' -or $script:ContextExpected -ne 8192 -or $script:ContextDirty -or $script:UI.ContextInput.IsEnabled -or $script:UI.SaveContextButton.IsEnabled) { throw 'Model change did not refresh editor / enforce read-only context.' }
    if (-not $script:UI.ContextStatus.Text.Contains(('Actual runtime: ' + (Show-Value 8192) + ' tokens'))) { throw 'Actual runtime context was not displayed.' }
    $script:UI.ModelSelector.SelectedValue = 'fixture-model'
    if ($script:ContextModel -cne 'fixture-model' -or $script:UI.ContextInput.Text -cne '131072' -or $script:ContextExpected -ne 131072 -or $script:ContextDirty -or -not $script:UI.ContextInput.IsEnabled -or $script:UI.SaveContextButton.IsEnabled) { throw 'Switching back did not restore the editable model and saved baseline.' }
    # SelectedIndex follows the same path as picker navigation, independently
    # of the SelectedValue setter's legacy event-ordering behavior.
    $script:UI.ModelSelector.SelectedIndex = 1
    if ($script:ContextModel -cne 'other-model' -or $script:UI.ContextInput.Text -cne '8192' -or $script:ContextExpected -ne 8192 -or $script:ContextDirty -or $script:UI.ContextInput.IsEnabled -or $script:UI.SaveContextButton.IsEnabled) { throw 'Picker navigation did not refresh the read-only model.' }
    $script:UI.ModelSelector.SelectedIndex = 0
    if ($script:ContextModel -cne 'fixture-model' -or $script:UI.ContextInput.Text -cne '131072' -or $script:ContextExpected -ne 131072 -or $script:ContextDirty -or -not $script:UI.ContextInput.IsEnabled -or $script:UI.SaveContextButton.IsEnabled) { throw 'Picker navigation did not restore the editable model and saved baseline.' }
    $script:UI.ContextInput.Text = '171000'
    $script:FixtureStartFailure = $true
    $script:UI.SaveContextButton.RaiseEvent([Windows.RoutedEventArgs]::new([Windows.Controls.Button]::ClickEvent))
    if ($null -ne $script:ActionJob -or $script:OperationNote -cne 'Unable to start operation worker.' -or $script:UI.ContextInput.Text -cne '171000') { throw 'Worker-start failure was hidden or discarded draft.' }
    $script:FixtureStartFailure = $false
    $script:UI.SaveContextButton.RaiseEvent([Windows.RoutedEventArgs]::new([Windows.Controls.Button]::ClickEvent))
    if ($script:FixtureWork.Count -ne 1 -or $script:UI.SaveContextButton.IsEnabled) { throw 'Actual Save click did not dispatch exactly one serialized worker.' }
    $work = $script:FixtureWork[0]
    if ($work.Kind -cne 'Control' -or $work.Operation -cne 'Context' -or $work.Payload.model -cne 'fixture-model' -or $work.Payload.context_size -isnot [int] -or $work.Payload.context_size -ne 171000 -or $work.Payload.expected_context_size -isnot [int] -or $work.Payload.expected_context_size -ne 131072) { throw 'Actual production Save handler dispatched wrong model, number, or baseline.' }
    $json = $work.Payload | ConvertTo-Json -Compress
    if ($json -notmatch '"context_size":171000' -or $json -notmatch '"expected_context_size":131072') { throw 'Context JSON did not contain numeric integers.' }
    # Execute the actual worker with only transport/process leaves replaced.
    # No real HTTP: preserve production route, identity checks and error path.
    $workerNode = $ast.Find({ param($node) $node -is [Management.Automation.Language.AssignmentStatementAst] -and $node.Left.Extent.Text -ceq '$script:Worker' }, $true)
    if ($null -eq $workerNode) { throw 'Missing production worker.' }
    $workerText = $workerNode.Right.Extent.Text
    $workerText = $workerText.Substring(1, $workerText.Length - 2)
    $transportNode = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Read-LocalJson' }, $true)
    $processNode = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Invoke-Provider' }, $true)
    if ($null -eq $transportNode -or $null -eq $processNode) { throw 'Production worker transport/process seam not found.' }
    $fixtureTransport = @'
function Read-LocalJson([string]$path, $body = $null) {
    $script:FixtureRequests.Add([pscustomobject]@{Path=$path;Body=$body})
    if ($path -ceq '/status' -and $null -eq $body) { return $script:FixtureStatus }
    if ($path -cne '/admin/context' -or $null -eq $body) { throw 'Unexpected fixture API request.' }
    if ($script:FixtureReject) { throw 'Synthetic backend busy rejection.' }
    $target = @($script:FixtureStatus.catalog | Where-Object { $_.id -ceq $body.model })
    if ($target.Count -ne 1 -or $target[0].context_size -ne $body.expected_context_size) { throw 'Synthetic backend context conflict.' }
    $target[0].context_size = $body.context_size
    $target[0].runtime_context_size = $null
    $target[0].context_qualification = 'unqualified'
    $script:FixtureStatus.state = 'unloaded'
    return [pscustomobject]@{ok=$true}
}
'@
    $workerText = $workerText.Replace($transportNode.Extent.Text, $fixtureTransport).Replace($processNode.Extent.Text, "function Invoke-Provider { throw 'Unexpected provider subprocess in context save.' }")
    if ($workerText.Contains('[Net.HttpWebRequest]::Create') -or $workerText.Contains('Diagnostics.ProcessStartInfo')) { throw 'Unsafe fixture: real transport/process leaf remains.' }
    $script:FixtureWorker = [ScriptBlock]::Create($workerText)
    $script:FixtureRequests = New-Object Collections.Generic.List[object]
    $script:FixtureStatus = $script:LastStatus
    $script:FixtureStatus.repo_id = 'wrong-repo'
    $untrusted = & $script:FixtureWorker 'Control' 'fixture-root' 'http://127.0.0.1:1' 'fixture-repo' 'fixture-python' 'Context' @{Value=$false} $work.Payload '' ''
    if ($untrusted.Kind -cne 'Failure' -or $script:FixtureRequests.Count -ne 1 -or $script:FixtureRequests[0].Path -cne '/status') { throw 'Unverified identity reached context mutation.' }
    $script:FixtureStatus.repo_id = 'fixture-repo'
    $script:FixtureRequests.Clear()
    $script:FixtureReject = $true
    $failed = & $script:FixtureWorker 'Control' 'fixture-root' 'http://127.0.0.1:1' 'fixture-repo' 'fixture-python' 'Context' @{Value=$false} $work.Payload '' ''
    if ($failed.Kind -cne 'Failure' -or $entry.context_size -ne 131072) { throw 'Backend rejection was hidden or changed saved state.' }
    $script:FixtureReject = $false
    $script:FixtureRequests.Clear()
    $saved = & $script:FixtureWorker 'Control' 'fixture-root' 'http://127.0.0.1:1' 'fixture-repo' 'fixture-python' 'Context' @{Value=$false} $work.Payload '' ''
    if ($saved.Kind -cne 'ActionOK' -or $entry.context_size -ne 171000 -or $entry.context_qualification -cne 'unqualified' -or $null -ne $entry.runtime_context_size -or $script:FixtureStatus.state -cne 'unloaded') { throw 'Production worker did not verify a lazy/unqualified save.' }
    if ($script:FixtureRequests.Count -ne 3 -or $script:FixtureRequests[0].Path -cne '/status' -or $script:FixtureRequests[1].Path -cne '/admin/context' -or $script:FixtureRequests[2].Path -cne '/status' -or $script:FixtureRequests[1].Body -ne $work.Payload) { throw 'Production worker used the wrong API path, payload, or verification sequence.' }
    $script:ActionJob = $null
    $script:ContextDirty = $false
    Update-Buttons
    foreach ($label in @('Saved total:', 'Actual runtime: none verified', 'Qualification: unqualified')) { if (-not $script:UI.ContextStatus.Text.Contains($label)) { throw ('Missing context distinction: ' + $label) } }
    Write-Output 'PASS: actual WPF Save click / production Begin-Control sends exact selected-model numeric 171000 and old saved baseline; worker uses /admin/context with verified before/after status and rejected-backend failure path (transport fixture only).'
    Render-Gpu ([pscustomobject]@{devices=@([pscustomobject]@{index=0;total_mib=16000;used_mib=4000;free_mib=12000});age_seconds=1})
    foreach ($label in @('Total','Used','Free','device-wide; not model attribution')) { if (-not $script:UI.GpuMemory.Text.Contains($label)) { throw ('Missing GPU label: ' + $label) } }
    $script:CanControl = $false
    Update-Buttons
    if ($script:UI.LoadButton.IsEnabled -or $script:UI.ModelSelector.IsEnabled) { throw 'Unverified/stale status permitted model controls.' }
    Write-Output 'PASS: production WPF picker/button/render functions with synthetic catalog, cooldown, busy, qualification, unavailable GPU and stale-status fixtures.'
    Write-Output 'NOT VERIFIED HERE: actual NVIDIA telemetry, live metrics/inference, HTTP transport/backend persistence, asynchronous control transport, UI responsiveness, tray lifetime, save dialogs, or provider busy/identity behavior.'
} finally { if ($null -ne $window) { $window.Close() } }
