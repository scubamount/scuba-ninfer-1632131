# Windows PowerShell 5.1, native WPF + notification-area monitor. No server autostart.
# Launch: powershell.exe -NoProfile -STA -File .\Monitor.ps1
[CmdletBinding()]
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($PSVersionTable.PSVersion.Major -lt 5 -or $env:OS -ne 'Windows_NT') {
    throw 'Monitor.ps1 requires Windows PowerShell 5.1 on Windows.'
}
if ([Threading.Thread]::CurrentThread.ApartmentState -ne 'STA') {
    throw 'Launch with powershell.exe -NoProfile -STA -File .\Monitor.ps1'
}
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase, System.Windows.Forms, System.Drawing
# Resolve junctions/symlinks just as Python Path.resolve() does; Resolve-Path alone
# can retain a junction alias and therefore produce the wrong checkout identity.
Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
public static class ProviderMonitorPath {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern SafeFileHandle CreateFile(string path, uint access, uint share,
        IntPtr security, uint creation, uint flags, IntPtr template);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern uint GetFinalPathNameByHandle(SafeFileHandle file, StringBuilder path,
        uint length, uint flags);
    public static string Resolve(string path) {
        using (var handle = CreateFile(path, 0, 7, IntPtr.Zero, 3, 0x02000000, IntPtr.Zero)) {
            if (handle.IsInvalid) throw new System.ComponentModel.Win32Exception();
            var buffer = new StringBuilder(32768);
            uint size = GetFinalPathNameByHandle(handle, buffer, (uint)buffer.Capacity, 0);
            if (size == 0 || size >= buffer.Capacity) throw new System.ComponentModel.Win32Exception();
            string result = buffer.ToString();
            if (result.StartsWith(@"\\?\UNC\")) return @"\\" + result.Substring(8);
            if (result.StartsWith(@"\\?\")) return result.Substring(4);
            return result;
        }
    }
}
'@
$script:Root = [ProviderMonitorPath]::Resolve($PSScriptRoot)
# Resolve once without launching Python; quoted executable paths remain arguments.
$Python = (Get-Command -Name $Python -CommandType Application -ErrorAction Stop).Source
$settings = Get-Content -Raw -LiteralPath (Join-Path $script:Root 'config\provider.json') | ConvertFrom-Json
if ($settings.host -ne '127.0.0.1' -or $settings.port -isnot [int] -or $settings.port -lt 1024 -or $settings.port -gt 65535) {
    throw 'Only the configured 127.0.0.1 listener with a valid port is supported.'
}
$script:Base = 'http://127.0.0.1:' + $settings.port
$sha = [Security.Cryptography.SHA256]::Create()
try {
    $script:RepoId = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($script:Root.ToLowerInvariant())))).Replace('-', '').ToLowerInvariant()
} finally { $sha.Dispose() }
$script:Unknown = [string][char]0x2014
$script:Cancelled = [hashtable]::Synchronized(@{Value = $false})
$script:PollJob = $null
$script:ActionJob = $null
$script:ExportJob = $null
$script:LastGood = $null
$script:LastMetrics = $null
$script:LastStatus = $null
$script:PollState = 'Checking'
$script:CanControl = $false
$script:NextPoll = [DateTime]::UtcNow
$script:Exiting = $false
$script:UpdatingModels = $false
$script:CatalogSignature = ''
$script:ContextModel = ''
$script:ContextExpected = $null
$script:ContextDirty = $false
$script:UpdatingContext = $false
$script:OperationNote = 'Monitor only. Start listener does not load a model. Close hides to tray; Exit monitor leaves the server running.'
$script:Pool = [RunspaceFactory]::CreateRunspacePool(1, 3)
$script:Pool.ApartmentState = 'MTA'
$script:Pool.Open()
# Static worker text plus typed AddArgument transport: never interpolate checkout
# paths into executable source. Each request has connect/read timeouts, no proxy,
# no redirects, and a response-size bound. Only the foreground thread touches WPF.
$script:Worker = {
    param($kind, $root, $base, $repoId, $python, $operation, $cancelled, $payload, $destination, $format)
    $ErrorActionPreference = 'Stop'
    Set-StrictMode -Version Latest
    function Field($obj, $name) {
        if ($null -ne $obj) {
            $p = $obj.PSObject.Properties[$name]
            if ($null -ne $p) { return $p.Value }
        }
        return $null
    }
    function Read-LocalJson([string]$path, $body = $null) {
        $request = [Net.HttpWebRequest]::Create($base + $path)
        $request.Proxy = $null
        $request.AllowAutoRedirect = $false
        $request.Timeout = 2000
        $request.ReadWriteTimeout = 2000
        $response = $null
        $reader = $null
        try {
            if ($null -ne $body) {
                if ($cancelled.Value) { throw 'Monitor closing; no further control sent.' }
                $request.Method = 'POST'
                $request.ContentType = 'application/json'
                $bytes = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $body -Compress))
                $request.ContentLength = $bytes.Length
                $stream = $request.GetRequestStream()
                try { $stream.Write($bytes, 0, $bytes.Length) } finally { $stream.Dispose() }
            }
            $response = $request.GetResponse()
            $reader = New-Object IO.StreamReader($response.GetResponseStream())
            $buffer = New-Object char[] 4096
            $text = New-Object Text.StringBuilder
            $deadline = [DateTime]::UtcNow.AddSeconds(4)
            do {
                if ($cancelled.Value) { throw 'Monitor closing.' }
                if ([DateTime]::UtcNow -gt $deadline) { throw 'Local response exceeded time bound.' }
                $read = $reader.Read($buffer, 0, $buffer.Length)
                if ($read -gt 0) { [void]$text.Append($buffer, 0, $read) }
                if ($text.Length -gt 2097152) { throw 'Local response exceeded size bound.' }
            } while ($read -gt 0)
            return ($text.ToString() | ConvertFrom-Json)
        } finally {
            if ($null -ne $reader) { $reader.Dispose() }
            if ($null -ne $response) { $response.Dispose() }
            $request.Abort()
        }
    }
    function Assert-Identity($value) {
        if ((Field $value 'service') -cne 'local-inference-provider' -or (Field $value 'repo_id') -cne $repoId) {
            throw 'IDENTITY: listener belongs to a different service or checkout. Controls blocked.'
        }
    }
    function Get-VerifiedStatus {
        $value = Read-LocalJson '/status'
        Assert-Identity $value
        return $value
    }
    function Is-Refused($errorRecord) {
        $exception = $errorRecord.Exception
        $transportFailure = $false
        while ($null -ne $exception) {
            if ($exception -is [Net.WebException] -and $exception.Status -in @([Net.WebExceptionStatus]::ConnectFailure, [Net.WebExceptionStatus]::Timeout)) { $transportFailure = $true }
            $exception = $exception.InnerException
        }
        if (-not $transportFailure) { return $false }
        # Windows can time out on a closed loopback port. Timeout alone never
        # permits Start: prove that no local listener owns the configured port.
        try {
            $port = ([Uri]$base).Port
            $listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
            return @($listeners | Where-Object { $_.Port -eq $port }).Count -eq 0
        } catch { return $false }
    }
    function Quote-NativeArgument([string]$value) {
        # No shell is involved. Windows file names cannot contain quotes or NUL.
        # Reject terminators and trailing slashes rather than accept ambiguous
        # WindowsPowerShell -File command-line parsing. Spaces and & are safe.
        if ($value -match '["\x00\r\n]' -or $value.EndsWith('\')) { throw 'Unsupported executable or script path.' }
        return '"' + $value + '"'
    }
    function Invoke-Provider([string]$verb, [string]$model = '') {
        if ($cancelled.Value) { throw 'Monitor closing; no further control sent.' }
        if ($verb -notin @('Start','Stop','Status','Unload','Load')) { throw 'Unsupported provider operation.' }
        # Always execute the shared lifecycle in Windows PowerShell 5.1, not a
        # GUI-thread invocation, shell command string, or direct admin request.
        $info = New-Object Diagnostics.ProcessStartInfo
        $info.FileName = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
        $info.Arguments = '-NoProfile -NonInteractive -File ' + (Quote-NativeArgument (Join-Path $root 'Provider.ps1')) + ' -Operation ' + $verb + ' -Python ' + (Quote-NativeArgument $python)
        $observeSeconds = 60
        if ($verb -eq 'Load') {
            if (-not $model) { throw 'Select a catalog model before loading.' }
            $info.Arguments += ' -Model ' + (Quote-NativeArgument $model)
            $configuration = Get-Content -Raw -LiteralPath (Join-Path $root 'config\provider.json') | ConvertFrom-Json
            $observeSeconds = [Math]::Max(60, [double]$configuration.startup_timeout_seconds + 40)
        }
        $info.WorkingDirectory = $root
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardError = $true
        $process = New-Object Diagnostics.Process
        $process.StartInfo = $info
        try {
            if (-not $process.Start()) { throw 'Could not start provider command.' }
            # Drain native output without retaining it, logging it, or executing
            # PowerShell callbacks on foreign threads. ExitCode carries failure.
            $process.BeginOutputReadLine()
            $process.BeginErrorReadLine()
            $deadline = [DateTime]::UtcNow.AddSeconds($observeSeconds)
            while (-not $process.WaitForExit(100)) {
                if ([DateTime]::UtcNow -gt $deadline) { throw 'Provider command exceeded observation timeout. Not retried or killed.' }
            }
            if ($process.ExitCode -ne 0) { throw ('Provider ' + $verb + ' failed or was rejected.') }
        } finally { $process.Dispose() }
    }
    try {
        if ($kind -eq 'Poll') {
            try { $status = Get-VerifiedStatus } catch {
                if (Is-Refused $_) { return [pscustomobject]@{Kind='Offline';Note='Listener not running. Start listener is manual.'} }
                if ($_.Exception.Message.StartsWith('IDENTITY:')) { return [pscustomobject]@{Kind='Untrusted';Note=$_.Exception.Message} }
                return [pscustomobject]@{Kind='Error';Note='Status unavailable or timed out. Data is stale; controls blocked.'}
            }
            $metrics = $null
            $note = ''
            try {
                $metrics = Read-LocalJson '/metrics'
                Assert-Identity $metrics
                # A restart must not mix one controller's status with another's totals.
                $confirmed = Get-VerifiedStatus
                if ((Field $status 'controller_pid') -ne (Field $confirmed 'controller_pid') -or (Field $metrics 'controller_pid') -ne (Field $confirmed 'controller_pid')) {
                    throw 'IDENTITY: listener changed during snapshot. Controls blocked until next verified poll.'
                }
            } catch {
                if ($_.Exception.Message.StartsWith('IDENTITY:')) {
                    return [pscustomobject]@{Kind='Untrusted';Note=$_.Exception.Message}
                }
                $metrics = $null
                $note = 'Metrics unavailable or timed out; counters are unknown. Status is verified.'
            }
            if ((Field $status 'metrics_error') -or (Field $metrics 'metrics_error')) {
                $note = 'METRICS DEGRADED: recording failed; counters or metadata logs may be incomplete.'
            } elseif ((Field $status 'history_incomplete') -or (Field $metrics 'history_incomplete')) {
                $note = 'HISTORY INCOMPLETE: recording has recovered, but earlier requests may be missing from lifetime totals.'
            }
            return [pscustomobject]@{Kind='Verified';Status=$status;Metrics=$metrics;Note=$note;At=[DateTime]::UtcNow}
        }
        if ($kind -eq 'Control') {
            if ($operation -eq 'Context') {
                $before = Get-VerifiedStatus
                $null = Read-LocalJson '/admin/context' $payload
                $confirmed = Get-VerifiedStatus
                if ((Field $before 'controller_pid') -ne (Field $confirmed 'controller_pid')) {
                    throw 'IDENTITY: listener changed during context save. Refresh before retrying.'
                }
                $saved = $null
                foreach ($entry in @(Field $confirmed 'catalog')) {
                    if ((Field $entry 'id') -ceq $payload.model) { $saved = $entry; break }
                }
                if ($null -eq $saved -or (Field $saved 'context_size') -ne $payload.context_size) { throw 'Saved context could not be verified.' }
                return [pscustomobject]@{Kind='ActionOK';Operation='Context';Note='Context saved and applied; next Load or inference uses the saved total. This control performs no generation. Saving is not qualification. Refreshing verified status.'}
            } elseif ($operation -eq 'Start') {
                try { $null = Get-VerifiedStatus } catch { if (-not (Is-Refused $_)) { throw } }
                Invoke-Provider 'Start'
                $null = Get-VerifiedStatus
            } else {
                $null = Get-VerifiedStatus
                Invoke-Provider 'Status'
                if ($operation -eq 'Restart') {
                    Invoke-Provider 'Stop'
                    # A successful /shutdown response can precede socket closure.
                    # Do not turn Start into a no-op against the retiring listener.
                    $deadline = [DateTime]::UtcNow.AddSeconds(20)
                    $gone = $false
                    do {
                        if ($cancelled.Value) { throw 'Monitor closing; restart cancelled before Start.' }
                        try { $null = Get-VerifiedStatus } catch {
                            if (Is-Refused $_) { $gone = $true; break }
                            throw
                        }
                        Start-Sleep -Milliseconds 200
                    } while ([DateTime]::UtcNow -lt $deadline)
                    if (-not $gone) { throw 'Stop did not finish in time; Start was not sent.' }
                    Invoke-Provider 'Start'
                    $null = Get-VerifiedStatus
                } else {
                    if ($operation -eq 'Load') { Invoke-Provider 'Load' ([string]$payload) }
                    else { Invoke-Provider $operation }
                    if ($operation -in @('Unload','Load')) { $null = Get-VerifiedStatus }
                }
            }
            return [pscustomobject]@{Kind='ActionOK';Note=($operation + ' completed. Refreshing verified status.')}
        }
        if ($kind -eq 'Export') {
            if ($format -eq 'CSV') {
                # A counter row keeps even an empty recent list useful. All rows
                # share the same schema; none serialize raw endpoint objects.
                $rows = New-Object Collections.Generic.List[object]
                $c = $payload.Counters
                $rows.Add([pscustomobject][ordered]@{
                    record_type='counters';scope=$payload.scope;model=$payload.model
                    time=$payload.last_verified_at;result=$payload.freshness
                    metrics_error=$payload.metrics_error;history_incomplete=$payload.history_incomplete
                    prompt_tokens=$c.prompt_tokens;cached_input_tokens=$c.cached_input_tokens
                    processed_prefill_tokens=$c.processed_prefill_tokens;generated_tokens=$c.generated_tokens
                    reasoning_tokens=$c.reasoning_tokens;requests=$c.requests;errors=$c.errors
                    weighted_prefill_tps=$c.weighted_prefill_tokens_per_second
                    weighted_decode_tps=$c.weighted_decode_tokens_per_second
                    end_to_end_ttft_seconds=$c.end_to_end_ttft_seconds
                    duration_seconds=$null;error_code=$null
                })
                foreach ($entry in $payload.Recent) {
                    $rows.Add([pscustomobject][ordered]@{
                        record_type='request';scope='recent';model=$entry.Model
                        time=$entry.Time;result=$entry.Result
                        metrics_error=$payload.metrics_error;history_incomplete=$payload.history_incomplete
                        prompt_tokens=$entry.Prompt;cached_input_tokens=$entry.Cached
                        processed_prefill_tokens=$entry.Prefill;generated_tokens=$entry.Generated
                        reasoning_tokens=$null;requests=$null;errors=$null
                        weighted_prefill_tps=$null;weighted_decode_tps=$null
                        end_to_end_ttft_seconds=$null;duration_seconds=$entry.Duration
                        error_code=$entry.ErrorCode
                    })
                }
                $rows.ToArray() | Export-Csv -LiteralPath $destination -NoTypeInformation -Encoding UTF8
            } else {
                $payload | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $destination -Encoding UTF8
            }
            return [pscustomobject]@{Kind='ExportOK';Note='Metadata export saved.'}
        }
        throw 'Unknown monitor work item.'
    } catch {
        # Do not echo provider/native output or backend exceptions into UI/logs.
        # Busy/identity errors remain failures; there is no force/retry fallback.
        $note = 'Operation failed or was rejected (busy, identity, timeout, or provider error). Server was not force-stopped. Inspect metadata logs.'
        if ($kind -eq 'Export') { $note = 'Export failed. Check destination permissions and available space.' }
        if ($_.Exception.Message.StartsWith('IDENTITY:')) { $note = $_.Exception.Message }
        return [pscustomobject]@{Kind='Failure';Note=$note}
    }
}
function Get-Field($obj, [string[]]$names) {
    foreach ($name in $names) {
        if ($null -eq $obj) { break }
        if ($obj -is [Collections.IDictionary]) {
            if ($obj.Contains($name) -and $null -ne $obj[$name]) { return $obj[$name] }
        } else {
            $property = $obj.PSObject.Properties[$name]
            if ($null -ne $property -and $null -ne $property.Value) { return $property.Value }
        }
    }
    return $null
}
function Show-Value($value, [string]$format = 'N0') {
    if ($null -eq $value -or $value -is [bool]) { return $script:Unknown }
    $number = 0.0
    if ([double]::TryParse([string]$value, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$number)) {
        if ([double]::IsNaN($number) -or [double]::IsInfinity($number) -or $number -lt 0) { return $script:Unknown }
        return $number.ToString($format)
    }
    return $script:Unknown
}
function Show-Text($value, [int]$limit = 160) {
    if ($null -eq $value -or [string]::IsNullOrWhiteSpace([string]$value)) { return $script:Unknown }
    $text = ([string]$value -replace '[\x00-\x1F\x7F]', ' ')
    return $text.Substring(0, [Math]::Min($limit, $text.Length))
}
function Start-Work([string]$kind, [string]$operation = '', $payload = $null, [string]$destination = '', [string]$format = '') {
    $ps = [PowerShell]::Create()
    $ps.RunspacePool = $script:Pool
    [void]$ps.AddScript($script:Worker.ToString()).AddArgument($kind).AddArgument($script:Root).AddArgument($script:Base).AddArgument($script:RepoId).AddArgument($Python).AddArgument($operation).AddArgument($script:Cancelled).AddArgument($payload).AddArgument($destination).AddArgument($format)
    try { return [pscustomobject]@{PowerShell=$ps;Handle=$ps.BeginInvoke();Kind=$kind} }
    catch { $ps.Dispose(); throw }
}
function Finish-Work($job) {
    try {
        $results = @($job.PowerShell.EndInvoke($job.Handle))
        # HadErrors can retain an already-caught closed-port error after a
        # successful restart, even when Streams.Error is empty. Require one
        # explicit outcome and reject actual unhandled error records instead.
        if ($job.PowerShell.Streams.Error.Count -gt 0 -or $results.Count -ne 1) { throw 'Worker failed.' }
        if ($results[0].Kind -notin @('Verified','Offline','Untrusted','Error','ActionOK','ExportOK','Failure')) { throw 'Invalid worker outcome.' }
        return $results[0]
    } catch { return [pscustomobject]@{Kind='Failure';Note='Monitor worker failed. No automatic retry of controls.'} }
    finally { $job.PowerShell.Dispose() }
}
[xml]$xaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
 xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml" Title="Local Inference Monitor"
 AutomationProperties.Name="Local Inference Monitor" Background="#0F172A" Foreground="#F8FAFC"
 FontFamily="Segoe UI" FontSize="14" WindowStartupLocation="CenterScreen" ResizeMode="CanResize">
 <Window.Resources>
  <Style TargetType="TextBlock"><Setter Property="TextWrapping" Value="Wrap"/></Style>
  <Style TargetType="Button">
   <Setter Property="Background" Value="#334155"/><Setter Property="Foreground" Value="#F8FAFC"/>
   <Setter Property="BorderBrush" Value="#64748B"/><Setter Property="BorderThickness" Value="1"/>
   <Setter Property="Padding" Value="16,10"/><Setter Property="Margin" Value="0,0,8,8"/>
   <Setter Property="MinHeight" Value="44"/><Setter Property="Cursor" Value="Hand"/>
   <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
    <Border x:Name="Chrome" AutomationProperties.AutomationId="Chrome" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="5" Padding="{TemplateBinding Padding}">
     <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center" RecognizesAccessKey="True"/>
    </Border><ControlTemplate.Triggers>
     <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Chrome" Property="Background" Value="#475569"/></Trigger>
     <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Chrome" Property="BorderBrush" Value="#F8FAFC"/><Setter TargetName="Chrome" Property="BorderThickness" Value="2"/></Trigger>
     <Trigger Property="IsPressed" Value="True"><Setter TargetName="Chrome" Property="Background" Value="#1E293B"/></Trigger>
     <Trigger Property="IsEnabled" Value="False"><Setter Property="Opacity" Value="0.45"/></Trigger>
    </ControlTemplate.Triggers></ControlTemplate></Setter.Value></Setter>
  </Style>
  <Style TargetType="ComboBox">
   <Setter Property="MinHeight" Value="40"/><Setter Property="Margin" Value="0,4,16,8"/>
   <Setter Property="Foreground" Value="#0F172A"/><Setter Property="Background" Value="#F1F5F9"/>
   <Setter Property="Padding" Value="8"/>
  </Style>
  <Style x:Key="Tile" TargetType="Border"><Setter Property="Background" Value="#1E293B"/><Setter Property="CornerRadius" Value="6"/><Setter Property="Padding" Value="16"/><Setter Property="Margin" Value="0,0,8,8"/></Style>
  <Style x:Key="Metric" TargetType="TextBlock"><Setter Property="TextWrapping" Value="Wrap"/><Setter Property="FontSize" Value="27"/><Setter Property="FontWeight" Value="SemiBold"/><Setter Property="Margin" Value="0,8,0,0"/></Style>
  <Style TargetType="DataGridColumnHeader"><Setter Property="Background" Value="#334155"/><Setter Property="Foreground" Value="#F8FAFC"/><Setter Property="Padding" Value="8"/></Style>
  <Style TargetType="DataGridCell"><Setter Property="Padding" Value="8,6"/><Setter Property="BorderThickness" Value="0"/><Style.Triggers><Trigger Property="IsSelected" Value="True"><Setter Property="Background" Value="#334155"/><Setter Property="Foreground" Value="#FFFFFF"/></Trigger></Style.Triggers></Style>
  <Style TargetType="DataGridRow"><Setter Property="Foreground" Value="#F8FAFC"/><Setter Property="Background" Value="#1E293B"/><Style.Triggers><Trigger Property="IsSelected" Value="True"><Setter Property="Background" Value="#334155"/></Trigger></Style.Triggers></Style>
 </Window.Resources>
 <ScrollViewer VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Disabled" Padding="24">
  <StackPanel>
   <TextBlock Text="LOCAL PROVIDER" FontSize="12" Foreground="#94A3B8" FontWeight="SemiBold"/>
   <TextBlock Text="Inference monitor" FontSize="30" FontWeight="SemiBold" Margin="0,4,0,8"/>
   <TextBlock x:Name="Endpoint" AutomationProperties.AutomationId="Endpoint" Foreground="#CBD5E1" Margin="0,0,0,16"/>
   <Border Style="{StaticResource Tile}"><StackPanel>
    <TextBlock x:Name="ListenerState" AutomationProperties.AutomationId="ListenerState" Text="Checking listener identity..." FontSize="20" FontWeight="SemiBold" AutomationProperties.Name="Listener status"/>
    <TextBlock x:Name="Freshness" AutomationProperties.AutomationId="Freshness" Text="No verified snapshot yet" Foreground="#CBD5E1" Margin="0,6,0,0"/>
    <TextBlock x:Name="ModelState" AutomationProperties.AutomationId="ModelState" Text="Model state: unknown" Margin="0,12,0,0" AutomationProperties.Name="Model status"/>
    <TextBlock x:Name="EngineDetails" AutomationProperties.AutomationId="EngineDetails" Text="Engine / model / context: unknown" TextWrapping="Wrap" Margin="0,6,0,0"/>
    <TextBlock x:Name="WorkCounts" AutomationProperties.AutomationId="WorkCounts" Text="Active / queued: unknown" TextWrapping="Wrap" Margin="0,6,0,0"/>
    <TextBlock x:Name="GpuMemory" AutomationProperties.AutomationId="GpuMemory" AutomationProperties.Name="Device-wide GPU memory" Text="GPU VRAM: unknown (device-wide; not model attribution)" TextWrapping="Wrap" Margin="0,12,0,0"/>
   </StackPanel></Border>
   <TextBlock Text="Model to load (independent of counter filter; selection alone does not load)"/>
   <ComboBox x:Name="ModelSelector" AutomationProperties.AutomationId="ModelSelector" AutomationProperties.Name="Model to load" SelectedValuePath="Id" TextSearch.TextPath="Label" HorizontalAlignment="Stretch" HorizontalContentAlignment="Stretch">
    <ComboBox.ItemTemplate><DataTemplate><TextBlock Text="{Binding Label}" TextWrapping="Wrap" MaxWidth="650"/></DataTemplate></ComboBox.ItemTemplate>
   </ComboBox>
   <TextBlock x:Name="SelectedModelNote" AutomationProperties.AutomationId="SelectedModelNote" Text="Verified catalog unavailable" Foreground="#CBD5E1" Margin="0,0,8,8"/>
   <TextBlock Text="Selected-model total context (tokens, input + output; exact integer)"/>
   <WrapPanel Margin="0,4,0,0">
    <TextBox x:Name="ContextInput" AutomationProperties.AutomationId="ContextInput" AutomationProperties.Name="Selected-model total context tokens" Width="180" MinHeight="44" Margin="0,0,8,8" Padding="8" VerticalContentAlignment="Center" Foreground="#0F172A" Background="#F1F5F9" ToolTip="Enter an exact whole-number token count within the catalog limits. No rounding or preset conversion."/>
    <Button x:Name="SaveContextButton" AutomationProperties.AutomationId="SaveContextButton" Content="_Save / Apply context" AutomationProperties.Name="Save and apply selected-model context" ToolTip="Save the selected model's total context only when idle. Unloads the runtime; the next Load or inference uses the saved value. No listener restart or generation."/>
   </WrapPanel>
   <TextBlock x:Name="ContextStatus" AutomationProperties.AutomationId="ContextStatus" Text="Saved / runtime context and qualification: unknown" Foreground="#CBD5E1" Margin="0,0,8,8"/>
   <TextBlock Text="Saving is not qualification. Custom contexts are unqualified until explicitly tested; the model stays unloaded until Load or inference. Other model settings, metrics and privacy are unchanged." Foreground="#94A3B8" Margin="0,0,8,8"/>
   <WrapPanel Margin="0,8,0,0">
    <Button x:Name="StartButton" AutomationProperties.AutomationId="StartButton" Content="_Start listener" AutomationProperties.Name="Start listener" ToolTip="Start the listener only. Models stay unloaded until explicit Load or an inference request."/>
    <Button x:Name="LoadButton" AutomationProperties.AutomationId="LoadButton" Content="_Load selected model" AutomationProperties.Name="Load selected model" ToolTip="Verify readiness through the shared controller. No synthetic generation. Rejected while busy; no retries."/>
    <Button x:Name="StopButton" AutomationProperties.AutomationId="StopButton" Content="S_top listener" AutomationProperties.Name="Stop listener" ToolTip="Provider rejects Stop while requests are active or queued."/>
    <Button x:Name="RestartButton" AutomationProperties.AutomationId="RestartButton" Content="_Restart listener" AutomationProperties.Name="Restart listener" ToolTip="Stop then Start; a failed or busy Stop prevents Start."/>
    <Button x:Name="UnloadButton" AutomationProperties.AutomationId="UnloadButton" Content="_Unload model" AutomationProperties.Name="Unload model" ToolTip="Release the model, keep listener available. Provider rejects this while busy."/>
    <Button x:Name="LogsButton" AutomationProperties.AutomationId="LogsButton" Content="Open _logs" AutomationProperties.Name="Open logs"/>
    <Button x:Name="ExportButton" AutomationProperties.AutomationId="ExportButton" Content="_Export" AutomationProperties.Name="Export metrics" ToolTip="JSON or CSV: selected counters and bounded recent metadata. No request content."/>
    <Button x:Name="ExitButton" AutomationProperties.AutomationId="ExitButton" Content="E_xit monitor" AutomationProperties.Name="Exit monitor" ToolTip="Exit this monitor only; leave the provider running."/>
   </WrapPanel>
   <TextBlock x:Name="OperationNote" AutomationProperties.AutomationId="OperationNote" Foreground="#CBD5E1" Margin="0,4,8,16" AutomationProperties.Name="Operation feedback"/>
   <WrapPanel>
    <StackPanel><TextBlock Text="Counter scope"/><ComboBox x:Name="ScopeFilter" AutomationProperties.AutomationId="ScopeFilter" Width="180" SelectedIndex="0" AutomationProperties.Name="Counter scope"><ComboBoxItem Content="Session"/><ComboBoxItem Content="Lifetime"/></ComboBox></StackPanel>
    <StackPanel><TextBlock Text="Model filter"/><ComboBox x:Name="ModelFilter" AutomationProperties.AutomationId="ModelFilter" MinWidth="240" MaxWidth="520" AutomationProperties.Name="Model filter"/></StackPanel>
   </WrapPanel>
   <TextBlock x:Name="CounterNote" AutomationProperties.AutomationId="CounterNote" Foreground="#94A3B8" Margin="0,4,8,12"/>
   <UniformGrid x:Name="MetricGrid" AutomationProperties.AutomationId="MetricGrid" Columns="4">
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Prompt tokens (total)"/><TextBlock x:Name="PromptTokens" AutomationProperties.AutomationId="PromptTokens" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Cached input tokens"/><TextBlock x:Name="CachedTokens" AutomationProperties.AutomationId="CachedTokens" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Processed prefill tokens"/><TextBlock x:Name="PrefillTokens" AutomationProperties.AutomationId="PrefillTokens" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Generated tokens (incl. reasoning)"/><TextBlock x:Name="GeneratedTokens" AutomationProperties.AutomationId="GeneratedTokens" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Reasoning tokens (subset)"/><TextBlock x:Name="ReasoningTokens" AutomationProperties.AutomationId="ReasoningTokens" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Requests / errors"/><TextBlock x:Name="RequestCounts" AutomationProperties.AutomationId="RequestCounts" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Weighted prefill tokens/s"/><TextBlock x:Name="PrefillRate" AutomationProperties.AutomationId="PrefillRate" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="Weighted decode tokens/s"/><TextBlock x:Name="DecodeRate" AutomationProperties.AutomationId="DecodeRate" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
    <Border Style="{StaticResource Tile}"><StackPanel><TextBlock Text="End-to-end TTFT (s)"/><TextBlock x:Name="Ttft" AutomationProperties.AutomationId="Ttft" Text="&#x2014;" Style="{StaticResource Metric}"/></StackPanel></Border>
   </UniformGrid>
   <TextBlock Text="Rates use backend-measured stage tokens / stage time, not stream chunks or request wall time. Missing telemetry is shown as unknown, never zero." Foreground="#94A3B8" Margin="0,4,8,20"/>
   <TextBlock Text="Recent requests and errors" FontSize="20" FontWeight="SemiBold" Margin="0,0,0,6"/>
   <TextBlock x:Name="RecentNote" AutomationProperties.AutomationId="RecentNote" Text="Metadata only. At most 100 recent rows; no prompts, responses, or raw error messages." Foreground="#94A3B8" Margin="0,0,0,12"/>
   <DataGrid x:Name="RecentTable" AutomationProperties.AutomationId="RecentTable" AutomationProperties.Name="Recent request metadata" Height="300" MinHeight="120" AutoGenerateColumns="False" IsReadOnly="True" CanUserAddRows="False" CanUserDeleteRows="False" CanUserResizeRows="False" EnableRowVirtualization="True" HeadersVisibility="Column" GridLinesVisibility="Horizontal" HorizontalGridLinesBrush="#334155" Background="#1E293B" Foreground="#F8FAFC" BorderBrush="#475569" ScrollViewer.HorizontalScrollBarVisibility="Auto" ScrollViewer.VerticalScrollBarVisibility="Auto">
    <DataGrid.Columns>
     <DataGridTextColumn Header="Time (UTC)" Binding="{Binding Time}" Width="170"/>
     <DataGridTextColumn Header="Model" Binding="{Binding Model}" Width="200"/>
     <DataGridTextColumn Header="Result" Binding="{Binding Result}" Width="110"/>
     <DataGridTextColumn Header="Prompt" Binding="{Binding Prompt}" Width="90"/>
     <DataGridTextColumn Header="Cached" Binding="{Binding Cached}" Width="90"/>
     <DataGridTextColumn Header="Prefill" Binding="{Binding Prefill}" Width="90"/>
     <DataGridTextColumn Header="Generated" Binding="{Binding Generated}" Width="100"/>
     <DataGridTextColumn Header="Duration (s)" Binding="{Binding Duration}" Width="110"/>
     <DataGridTextColumn Header="Error code" Binding="{Binding ErrorCode}" Width="160"/>
    </DataGrid.Columns>
   </DataGrid>
   <TextBlock Text="Save / Apply persists only the selected model's total context. No scheduled task, startup item, service, default-model change, or inference request is created by this window." Foreground="#94A3B8" Margin="0,16,8,8"/>
  </StackPanel>
 </ScrollViewer>
</Window>
'@
$reader = New-Object Xml.XmlNodeReader $xaml
$script:Window = [Windows.Markup.XamlReader]::Load($reader)
$reader.Close()
$script:UI = @{}
# Explicit names make the automation contract auditable without generated code.
foreach ($name in @('Endpoint','ListenerState','Freshness','ModelState','EngineDetails','WorkCounts','GpuMemory','ModelSelector','SelectedModelNote','ContextInput','SaveContextButton','ContextStatus','LoadButton','StartButton','StopButton','RestartButton','UnloadButton','LogsButton','ExportButton','ExitButton','ScopeFilter','ModelFilter','OperationNote','CounterNote','MetricGrid','PromptTokens','CachedTokens','PrefillTokens','GeneratedTokens','ReasoningTokens','RequestCounts','PrefillRate','DecodeRate','Ttft','RecentTable','RecentNote')) {
    $script:UI[$name] = $script:Window.FindName($name)
}
$area = [Windows.SystemParameters]::WorkArea
$script:Window.Width = [Math]::Min(1180, $area.Width)
$script:Window.Height = [Math]::Min(980, $area.Height)
$script:Window.MinWidth = [Math]::Min(600, $area.Width)
$script:Window.MinHeight = [Math]::Min(440, $area.Height)
$script:Window.MaxHeight = $area.Height
$script:UI.Endpoint.Text = $script:Base + ' | ' + $script:Root
$null = $script:UI.ModelFilter.Items.Add('All models')
$script:UI.ModelFilter.SelectedIndex = 0
$script:CurrentRecent = @()
$script:CurrentCounters = $null
function Get-SelectedScope {
    if ($script:UI.ScopeFilter.SelectedIndex -eq 1) { return 'lifetime' }
    return 'session'
}
function Get-SelectedModel {
    if ($null -eq $script:UI.ModelFilter.SelectedItem) { return 'All models' }
    return [string]$script:UI.ModelFilter.SelectedItem
}
function Get-ModelEntry($metrics, [string]$model) {
    $models = Get-Field $metrics @('models')
    if ($null -eq $models) { return $null }
    # Canonical schema: models = {model_id: {session: {...}, lifetime: {...}}}.
    # Also tolerate array records with model/model_id/id and scope-first maps.
    if ($models -is [array]) {
        foreach ($entry in $models) { if ((Get-Field $entry @('model','model_id','id')) -ceq $model) { return $entry } }
        return $null
    }
    return Get-Field $models @($model)
}
function Select-Counters {
    $scope = Get-SelectedScope
    $model = Get-SelectedModel
    if ($model -eq 'All models') { return Get-Field $script:LastMetrics @($scope) }
    $entry = Get-ModelEntry $script:LastMetrics $model
    $counters = Get-Field $entry @($scope)
    if ($null -eq $counters) {
        $scopedModels = Get-Field (Get-Field $script:LastMetrics @($scope)) @('models')
        $counters = Get-Field $scopedModels @($model)
    }
    return $counters
}
function Get-WeightedRate($counters, [string]$stage) {
    # Prefer server-computed, weighted rates. Only derive from explicitly paired
    # stage token/time sums; never from total generated / end-to-end wall time.
    $rate = Get-Field $counters @(( $stage + '_tokens_per_second'), ($stage + '_tps'), ('weighted_' + $stage + '_tps'))
    if ($null -ne $rate) { return $rate }
    $tokens = Get-Field $counters @(($stage + '_rate_tokens'), ($stage + '_timed_tokens'))
    $seconds = Get-Field $counters @(($stage + '_seconds'), ($stage + '_time_seconds'))
    $tokenNumber = 0.0
    $secondNumber = 0.0
    $culture = [Globalization.CultureInfo]::InvariantCulture
    $style = [Globalization.NumberStyles]::Float
    if ($null -ne $tokens -and $null -ne $seconds -and [double]::TryParse([string]$tokens, $style, $culture, [ref]$tokenNumber) -and [double]::TryParse([string]$seconds, $style, $culture, [ref]$secondNumber) -and $secondNumber -gt 0 -and $tokenNumber -ge 0) { return ($tokenNumber / $secondNumber) }
    return $null
}
function New-SafeRecent($entry) {
    # Explicit allowlist: never bind/export a raw endpoint object or error.message.
    $code = Get-Field $entry @('error_code','error_type')
    if ($null -ne $code -and [string]$code -notmatch '^[A-Za-z0-9_.:-]{1,80}$') { $code = 'error' }
    $result = Get-Field $entry @('result','status','outcome')
    $success = Get-Field $entry @('success')
    if ($success -is [bool]) { if ($success) { $result = 'succeeded' } else { $result = 'failed' } }
    if ($null -ne $result -and [string]$result -notmatch '^[A-Za-z0-9_.:-]{1,40}$') { $result = 'unknown' }
    $timestamp = Get-Field $entry @('completed_at','timestamp','time','started_at')
    $date = [DateTimeOffset]::MinValue
    $timeText = $script:Unknown
    if ($null -ne $timestamp) {
        if ($timestamp -is [ValueType] -and $timestamp -isnot [bool]) {
            try { $timeText = [DateTimeOffset]::FromUnixTimeMilliseconds([long]([double]$timestamp * 1000)).UtcDateTime.ToString('yyyy-MM-dd HH:mm:ss') } catch { }
        } elseif ([DateTimeOffset]::TryParse([string]$timestamp, [ref]$date)) { $timeText = $date.UtcDateTime.ToString('yyyy-MM-dd HH:mm:ss') }
    }
    return [pscustomobject][ordered]@{
        Time=$timeText; Model=(Show-Text (Get-Field $entry @('model','model_id')) 160)
        Result=(Show-Text $result 40)
        Prompt=(Show-Value (Get-Field $entry @('prompt_tokens','input_tokens')))
        Cached=(Show-Value (Get-Field $entry @('cached_input_tokens','cached_tokens')))
        Prefill=(Show-Value (Get-Field $entry @('processed_prefill_tokens','prefill_tokens')))
        Generated=(Show-Value (Get-Field $entry @('generated_tokens','completion_tokens','output_tokens')))
        Duration=(Show-Value (Get-Field $entry @('wall_s','duration_seconds','elapsed_seconds','wall_seconds')) 'N2')
        ErrorCode=(Show-Text $code 80)
    }
}
function Render-Counters {
    $c = Select-Counters
    $script:CurrentCounters = [pscustomobject][ordered]@{
        prompt_tokens=(Get-Field $c @('prompt_tokens','input_tokens'))
        cached_input_tokens=(Get-Field $c @('cached_input_tokens','cached_tokens'))
        processed_prefill_tokens=(Get-Field $c @('processed_prefill_tokens','prefill_tokens'))
        generated_tokens=(Get-Field $c @('generated_tokens','completion_tokens','output_tokens'))
        reasoning_tokens=(Get-Field $c @('reasoning_tokens'))
        requests=(Get-Field $c @('requests','request_count','total_requests'))
        errors=(Get-Field $c @('failed','errors','error_count','failed_requests'))
        end_to_end_ttft_seconds=(Get-Field $c @('ttft_s','ttft_seconds'))
        weighted_prefill_tokens_per_second=(Get-WeightedRate $c 'prefill')
        weighted_decode_tokens_per_second=(Get-WeightedRate $c 'decode')
    }
    $v = $script:CurrentCounters
    $script:UI.PromptTokens.Text = Show-Value $v.prompt_tokens
    $script:UI.CachedTokens.Text = Show-Value $v.cached_input_tokens
    $script:UI.PrefillTokens.Text = Show-Value $v.processed_prefill_tokens
    $script:UI.GeneratedTokens.Text = Show-Value $v.generated_tokens
    $script:UI.ReasoningTokens.Text = Show-Value $v.reasoning_tokens
    $script:UI.RequestCounts.Text = (Show-Value $v.requests) + ' / ' + (Show-Value $v.errors)
    $script:UI.PrefillRate.Text = Show-Value $v.weighted_prefill_tokens_per_second 'N1'
    $script:UI.DecodeRate.Text = Show-Value $v.weighted_decode_tokens_per_second 'N1'
    $script:UI.Ttft.Text = Show-Value $v.end_to_end_ttft_seconds 'N2'
    $scope = Get-SelectedScope
    $model = Get-SelectedModel
    $script:UI.CounterNote.Text = $scope + ' counters | ' + $model + ' | Unknown = ' + $script:Unknown + '. Lifetime is limited to retained provider telemetry.'
    $recent = @(Get-Field $script:LastMetrics @('recent'))
    $rows = New-Object Collections.Generic.List[object]
    foreach ($entry in $recent) {
        if ($null -eq $entry) { continue }
        if ($model -ne 'All models' -and (Get-Field $entry @('model','model_id')) -cne $model) { continue }
        $rows.Add((New-SafeRecent $entry))
        if ($rows.Count -ge 100) { break }
    }
    $script:CurrentRecent = @($rows.ToArray())
    $script:UI.RecentTable.ItemsSource = $script:CurrentRecent
    $script:UI.RecentNote.Text = 'Metadata only | latest retained rows (maximum 100), independent of counter scope | no prompts, responses, or raw errors.'
}
function Update-Models {
    $selection = Get-SelectedModel
    $names = New-Object Collections.Generic.List[string]
    $models = Get-Field $script:LastMetrics @('models')
    if ($null -ne $models) {
        if ($models -is [array]) {
            foreach ($entry in $models) {
                $name = Get-Field $entry @('model','model_id','id')
                if ($null -ne $name) { $names.Add([string]$name) }
            }
        } else {
            foreach ($property in $models.PSObject.Properties) { $names.Add($property.Name) }
        }
    }
    $script:UpdatingModels = $true
    try {
        $script:UI.ModelFilter.Items.Clear()
        $null = $script:UI.ModelFilter.Items.Add('All models')
        foreach ($name in @($names | Sort-Object -Unique)) { $null = $script:UI.ModelFilter.Items.Add($name) }
        if ($script:UI.ModelFilter.Items.Contains($selection)) { $script:UI.ModelFilter.SelectedItem = $selection }
        else { $script:UI.ModelFilter.SelectedIndex = 0 }
    } finally { $script:UpdatingModels = $false }
}
function Get-ControlEntry {
    # Legacy WPF can raise SelectionChanged inside SelectedValue coercion,
    # before that DP commits. SelectedItem is already current at the event.
    $selected = Get-Field $script:UI.ModelSelector.SelectedItem @('Id')
    foreach ($entry in @(Get-Field $script:LastStatus @('catalog'))) {
        if ($null -ne $entry -and (Get-Field $entry @('id')) -ceq $selected) { return $entry }
    }
    return $null
}
function Update-ContextEditor($entry) {
    $model = [string](Get-Field $entry @('id'))
    # Polls may refresh labels, never a draft or focused input. Preserve the
    # original saved value for optimistic concurrency, not the newest poll.
    if ($script:ContextModel -cne $model -or (-not $script:ContextDirty -and -not $script:UI.ContextInput.IsKeyboardFocusWithin)) {
        $script:UpdatingContext = $true
        try {
            $script:ContextModel = $model
            $script:ContextExpected = Get-Field $entry @('context_size')
            $script:UI.ContextInput.Text = [string]$script:ContextExpected
            $script:ContextDirty = $false
        } finally { $script:UpdatingContext = $false }
    }
    $runtime = Get-Field $entry @('runtime_context_size')
    $runtimeText = 'none verified (unloaded / not ready)'
    if ($null -ne $runtime) { $runtimeText = (Show-Value $runtime) + ' tokens' }
    $script:UI.ContextStatus.Text = 'Saved total: ' + (Show-Value (Get-Field $entry @('context_size'))) + ' tokens | Actual runtime: ' + $runtimeText + ' | Qualification: ' + (Show-Text (Get-Field $entry @('context_qualification')))
    $script:UI.ContextStatus.Text += ' | Allowed total: ' + (Show-Value (Get-Field $entry @('context_min'))) + ' to ' + (Show-Value (Get-Field $entry @('context_max'))) + ' tokens'
    if ($null -eq $entry -or -not $script:CanControl) { $script:UI.ContextStatus.Text = 'Saved / runtime context and qualification unavailable or stale.' }
}
function Get-ContextInput($entry) {
    $text = $script:UI.ContextInput.Text
    $number = 0
    if ($text -notmatch '^[0-9]+$' -or -not [int]::TryParse($text, [Globalization.NumberStyles]::None, [Globalization.CultureInfo]::InvariantCulture, [ref]$number)) { return $null }
    $minimum = Get-Field $entry @('context_min')
    $maximum = Get-Field $entry @('context_max')
    if ($null -eq $minimum -or $null -eq $maximum -or $number -lt $minimum -or $number -gt $maximum) { return $null }
    return $number
}
function Update-ControlModels {
    if ($null -eq $script:LastStatus) { return }
    $selection = $script:UI.ModelSelector.SelectedValue
    $items = New-Object Collections.Generic.List[object]
    foreach ($entry in @(Get-Field $script:LastStatus @('catalog'))) {
        if ($null -eq $entry) { continue }
        $id = Get-Field $entry @('id')
        if ($id -isnot [string] -or -not $id) { continue }
        $label = (Show-Text (Get-Field $entry @('name','id')) 240) + ' | ' + (Show-Text $id 160)
        $items.Add([pscustomobject]@{Id=$id;Label=$label})
    }
    $signature = ConvertTo-Json -InputObject @($items.ToArray()) -Compress
    # Do not rebuild an open picker on every status/cooldown refresh.
    if ($signature -ceq $script:CatalogSignature) { return }
    $script:CatalogSignature = $signature
    $script:UpdatingModels = $true
    try {
        $script:UI.ModelSelector.ItemsSource = @($items.ToArray())
        $script:UI.ModelSelector.SelectedValue = $selection
        if ($script:UI.ModelSelector.SelectedIndex -lt 0) {
            $script:UI.ModelSelector.SelectedValue = Get-Field $script:LastStatus @('model')
            if ($script:UI.ModelSelector.SelectedIndex -lt 0 -and $items.Count -gt 0) { $script:UI.ModelSelector.SelectedIndex = 0 }
        }
    } finally { $script:UpdatingModels = $false }
}
function Render-Gpu($gpu) {
    $lines = New-Object Collections.Generic.List[string]
    foreach ($device in @(Get-Field $gpu @('devices'))) {
        if ($null -eq $device) { continue }
        $lines.Add(('GPU ' + (Show-Value (Get-Field $device @('index'))) + ' VRAM (MiB) | Total ' + (Show-Value (Get-Field $device @('total_mib'))) + ' | Used ' + (Show-Value (Get-Field $device @('used_mib'))) + ' | Free ' + (Show-Value (Get-Field $device @('free_mib')))))
    }
    if ($lines.Count -eq 0) { $lines.Add('GPU VRAM total / used / free: ' + $script:Unknown + ' (telemetry unavailable; controls unaffected)') }
    else { $lines.Add('Sample age at snapshot: ' + (Show-Value (Get-Field $gpu @('age_seconds')) 'N1') + ' s') }
    $lines.Add('device-wide; not model attribution')
    $script:UI.GpuMemory.Text = [string]::Join([Environment]::NewLine, $lines.ToArray())
}
function Update-Buttons {
    $idle = ($null -eq $script:ActionJob)
    $fresh = $script:CanControl -and $null -ne $script:LastGood -and ([DateTime]::UtcNow - $script:LastGood).TotalSeconds -lt 12
    $script:UI.StartButton.IsEnabled = $idle -and ($script:PollState -eq 'Offline' -or $fresh)
    $state = Get-Field $script:LastStatus @('state')
    $busy = (Get-Field $script:LastStatus @('active_requests')) -gt 0 -or (Get-Field $script:LastStatus @('queued_requests')) -gt 0 -or $state -in @('loading','unloading') -or [bool](Get-Field $script:LastStatus @('control_operation'))
    $qualification = $null -ne (Get-Field $script:LastStatus @('qualification_run'))
    foreach ($name in @('StopButton','RestartButton','UnloadButton')) { $script:UI[$name].IsEnabled = $idle -and $fresh -and -not $busy -and -not $qualification }
    $entry = Get-ControlEntry
    Update-ContextEditor $entry
    $context = Get-ContextInput $entry
    $editable = (Get-Field $entry @('context_editable')) -eq $true
    $script:UI.ContextInput.IsEnabled = $idle -and $fresh -and $editable
    $script:UI.SaveContextButton.IsEnabled = $idle -and $fresh -and -not $busy -and -not $qualification -and $editable -and $null -ne $context -and $null -ne $script:ContextExpected -and $context -ne $script:ContextExpected
    $cooldown = Get-Field $entry @('retry_after_seconds')
    $script:UI.LoadButton.IsEnabled = $idle -and $fresh -and -not $busy -and -not $qualification -and $null -ne $entry -and -not ($cooldown -gt 0)
    $script:UI.ModelSelector.IsEnabled = $idle -and $fresh
    if (-not $fresh) { $script:UI.SelectedModelNote.Text = 'Verified catalog unavailable or stale. Model controls blocked.' }
    elseif ($null -eq $entry) { $script:UI.SelectedModelNote.Text = 'Select an available catalog model. Selection alone does not load.' }
    else {
        $script:UI.SelectedModelNote.Text = 'Selected: ' + (Show-Text (Get-Field $entry @('id'))) + ' | ' + (Show-Text (Get-Field $entry @('engine'))) + ' | ' + (Show-Value (Get-Field $entry @('context_size'))) + ' tokens'
        if ($cooldown -gt 0) { $script:UI.SelectedModelNote.Text += ' | Cooldown: ' + (Show-Value $cooldown 'N0') + ' s. No automatic retry.' }
        elseif ($busy) { $script:UI.SelectedModelNote.Text += ' | Controller busy; Load/Unload/Stop/Save are blocked.' }
        elseif ($qualification) { $script:UI.SelectedModelNote.Text += ' | Qualification owns admission; controls blocked.' }
    }
    $script:UI.ExportButton.IsEnabled = $null -eq $script:ExportJob -and $null -ne $script:LastMetrics
    $script:UI.OperationNote.Text = $script:OperationNote
}
function Apply-Poll($result) {
    $script:PollState = $result.Kind
    $script:CanControl = $false
    if ($result.Kind -eq 'Verified') {
        $script:CanControl = $true
        $script:LastGood = $result.At
        $script:LastStatus = $result.Status
        $script:LastMetrics = $result.Metrics
        $script:UI.ListenerState.Text = 'Listener running | checkout identity verified'
        $script:UI.ListenerState.Foreground = '#86EFAC'
        $script:UI.ModelState.Text = 'Model state: ' + (Show-Text (Get-Field $result.Status @('state')))
        $loaded = Get-Field $result.Status @('loaded_model')
        if ($null -ne $loaded) { $script:UI.ModelState.Text += ' | Loaded: ' + (Show-Text $loaded) }
        else { $script:UI.ModelState.Text += ' | Loaded: none ready' }
        $failureCode = Get-Field $result.Status @('error_code')
        if ($null -ne $failureCode) {
            $script:UI.ModelState.Text += ' | Startup: ' + (Show-Text $failureCode 40)
            $script:UI.ModelState.Text += ' | Retry after ' + (Show-Value (Get-Field $result.Status @('retry_after_seconds')) 'N0') + ' s'
            if ($failureCode -eq 'memory_admission') { $script:UI.ModelState.Text += ' | Desktop GPU headroom insufficient; context and precision were preserved.' }
        }
        $script:UI.EngineDetails.Text = 'Controller selected/last engine: ' + (Show-Text (Get-Field $result.Status @('engine','engine_kind'))) + ' | Model: ' + (Show-Text (Get-Field $result.Status @('model_display_name','model'))) + ' | Context: ' + (Show-Value (Get-Field $result.Status @('context_size','context'))) + ' tokens | Owned PID: ' + (Show-Value (Get-Field $result.Status @('pid')))
        $script:UI.WorkCounts.Text = 'Active work (incl. explicit load): ' + (Show-Value (Get-Field $result.Status @('active_requests'))) + ' | Queued requests: ' + (Show-Value (Get-Field $result.Status @('queued_requests')))
        Render-Gpu (Get-Field $result.Status @('gpu'))
        $live = @(Get-Field $result.Metrics @('active'))
        foreach ($entry in $live) {
            if ($null -eq $entry) { continue }
            $script:UI.WorkCounts.Text += ' | Live reported output: ' + (Show-Value (Get-Field $entry @('generated_tokens'))) + ' tokens; decode ' + (Show-Value (Get-Field $entry @('decode_tps')) 'N1') + ' tok/s'
            break
        }
        $script:UI.Freshness.Text = 'Verified ' + $result.At.ToLocalTime().ToString('HH:mm:ss') + ' | ' + $result.Note
    } else {
        $script:LastStatus = $null
        $script:LastMetrics = $null
        $script:UI.ListenerState.Text = $result.Kind + ' | ' + $result.Note
        $script:UI.ListenerState.Foreground = '#FDE68A'
        $script:UI.ModelState.Text = 'Model state: ' + $script:Unknown
        $script:UI.EngineDetails.Text = 'Engine / model / context: ' + $script:Unknown
        $script:UI.WorkCounts.Text = 'Active / queued: ' + $script:Unknown
        Render-Gpu $null
        $last = 'none'
        if ($null -ne $script:LastGood) { $last = $script:LastGood.ToLocalTime().ToString('HH:mm:ss') }
        $script:UI.Freshness.Text = 'Stale / unavailable. Last verified status: ' + $last
    }
    Update-Models
    Update-ControlModels
    Render-Counters
    Update-Buttons
}
function Begin-Control([string]$operation) {
    if ($null -ne $script:ActionJob) { return }
    Update-Buttons
    $selected = $script:UI.ModelSelector.SelectedValue
    $payload = $selected
    if ($operation -eq 'Context') {
        if (-not $script:UI.SaveContextButton.IsEnabled) { return }
        $context = Get-ContextInput (Get-ControlEntry)
        if ($null -eq $context) { return }
        $payload = [pscustomobject]@{model=[string]$selected;context_size=[int]$context;expected_context_size=[int]$script:ContextExpected}
    }
    if ($operation -eq 'Load' -and $null -eq (Get-ControlEntry)) { return }
    $script:OperationNote = $operation + ' in progress. The provider enforces identity and busy checks; controls never force-kill.'
    try { $script:ActionJob = Start-Work 'Control' $operation $payload }
    catch { $script:OperationNote = 'Unable to start operation worker.' }
    Update-Buttons
}
$script:UI.StartButton.Add_Click({ Begin-Control 'Start' })
$script:UI.LoadButton.Add_Click({ Begin-Control 'Load' })
$script:UI.SaveContextButton.Add_Click({ Begin-Control 'Context' })
$script:UI.ContextInput.Add_TextChanged({ if (-not $script:UpdatingContext) { $script:ContextDirty = $true; Update-Buttons } })
$script:UI.ModelSelector.Add_SelectionChanged({ if (-not $script:UpdatingModels) { Update-Buttons } })
$script:UI.StopButton.Add_Click({ Begin-Control 'Stop' })
$script:UI.RestartButton.Add_Click({ Begin-Control 'Restart' })
$script:UI.UnloadButton.Add_Click({ Begin-Control 'Unload' })
$script:UI.ScopeFilter.Add_SelectionChanged({ if (-not $script:UpdatingModels) { Render-Counters } })
$script:UI.ModelFilter.Add_SelectionChanged({ if (-not $script:UpdatingModels) { Render-Counters } })
$script:UI.LogsButton.Add_Click({
    try {
        $path = Join-Path $script:Root 'state'
        if (-not (Test-Path -LiteralPath $path -PathType Container)) { throw 'No logs directory yet.' }
        $info = New-Object Diagnostics.ProcessStartInfo
        $info.FileName = $path
        $info.UseShellExecute = $true
        $null = [Diagnostics.Process]::Start($info)
        $script:OperationNote = 'Opened provider state directory. Logs contain metadata only.'
    } catch { $script:OperationNote = 'No log directory available, or Windows could not open it.' }
    Update-Buttons
})
$script:UI.ExportButton.Add_Click({
    $dialog = New-Object Microsoft.Win32.SaveFileDialog
    $dialog.Title = 'Export provider metadata'
    $dialog.Filter = 'JSON snapshot (*.json)|*.json|CSV counters and recent metadata (*.csv)|*.csv'
    $dialog.FileName = 'provider-metadata-' + [DateTime]::Now.ToString('yyyyMMdd-HHmmss')
    $dialog.AddExtension = $true
    $dialog.OverwritePrompt = $true
    if ($dialog.ShowDialog($script:Window) -eq $true) {
        $payload = [pscustomobject][ordered]@{
            service='local-inference-provider';repo_id=$script:RepoId
            exported_at=[DateTime]::UtcNow.ToString('o');last_verified_at=$script:LastGood.ToString('o')
            freshness=$script:PollState;scope=(Get-SelectedScope);model=(Get-SelectedModel)
            metrics_error=(Get-Field $script:LastMetrics @('metrics_error'))
            history_incomplete=[bool](Get-Field $script:LastMetrics @('history_incomplete'))
            Counters=$script:CurrentCounters;Recent=$script:CurrentRecent
        }
        $format = 'JSON'
        if ($dialog.FilterIndex -eq 2) { $format = 'CSV' }
        try {
            $script:ExportJob = Start-Work 'Export' '' $payload $dialog.FileName $format
            $script:OperationNote = 'Saving metadata export...'
        } catch { $script:OperationNote = 'Unable to start export worker.' }
        Update-Buttons
    }
})
$script:Tray = New-Object System.Windows.Forms.NotifyIcon
$script:Tray.Icon = [Drawing.SystemIcons]::Application
$script:Tray.Text = 'Local Inference Provider Monitor'
$script:Tray.Visible = $true
$script:TrayMenu = New-Object System.Windows.Forms.ContextMenuStrip
$showItem = $script:TrayMenu.Items.Add('Show monitor')
$exitItem = $script:TrayMenu.Items.Add('Exit monitor (leave server running)')
$script:Tray.ContextMenuStrip = $script:TrayMenu
function Show-Monitor {
    $script:Window.Show()
    $script:Window.WindowState = 'Normal'
    $null = $script:Window.Activate()
}
function Exit-Monitor {
    $script:Exiting = $true
    $script:Window.Close()
}
$showItem.Add_Click({ Show-Monitor })
$exitItem.Add_Click({ Exit-Monitor })
$script:Tray.Add_DoubleClick({ Show-Monitor })
$script:UI.ExitButton.Add_Click({ Exit-Monitor })
$script:Window.Add_Closing({
    param($sender, $eventArgs)
    if (-not $script:Exiting) { $eventArgs.Cancel = $true; $script:Window.Hide() }
})
$script:Window.Add_StateChanged({ if ($script:Window.WindowState -eq 'Minimized') { $script:Window.Hide() } })
$script:Window.Add_SizeChanged({
    if ($script:Window.ActualWidth -lt 1000) { $script:UI.MetricGrid.Columns = 2 }
    else { $script:UI.MetricGrid.Columns = 4 }
})
$script:Timer = New-Object Windows.Threading.DispatcherTimer
$script:Timer.Interval = [TimeSpan]::FromMilliseconds(150)
$script:Timer.Add_Tick({
    try {
        if ($null -ne $script:PollJob -and $script:PollJob.Handle.IsCompleted) {
            $result = Finish-Work $script:PollJob
            $script:PollJob = $null
            Apply-Poll $result
            $script:NextPoll = [DateTime]::UtcNow.AddSeconds(2)
        }
        if ($null -ne $script:ActionJob -and $script:ActionJob.Handle.IsCompleted) {
            $result = Finish-Work $script:ActionJob
            $script:ActionJob = $null
            $script:OperationNote = $result.Note
            if ($result.Kind -eq 'ActionOK' -and (Get-Field $result @('Operation')) -eq 'Context') { $script:ContextDirty = $false }
            $script:CanControl = $false
            $script:NextPoll = [DateTime]::UtcNow
        }
        if ($null -ne $script:ExportJob -and $script:ExportJob.Handle.IsCompleted) {
            $result = Finish-Work $script:ExportJob
            $script:ExportJob = $null
            $script:OperationNote = $result.Note
        }
        if ($null -eq $script:PollJob -and [DateTime]::UtcNow -ge $script:NextPoll) {
            $script:PollJob = Start-Work 'Poll'
        }
        if ($null -ne $script:LastGood -and ([DateTime]::UtcNow - $script:LastGood).TotalSeconds -ge 12 -and $script:PollState -eq 'Verified') {
            $script:CanControl = $false
            $script:PollState = 'Stale'
            $script:UI.ListenerState.Text = 'Stale | waiting for verified listener status'
            $script:UI.ListenerState.Foreground = '#FDE68A'
            $script:UI.Freshness.Text = 'STALE: no verified status for 12 seconds. Controls blocked.'
            $script:UI.ModelState.Text = 'Model state: unknown (last snapshot stale)'
            Render-Gpu $null
        }
        Update-Buttons
    } catch {
        $script:CanControl = $false
        $script:OperationNote = 'Monitor refresh failed. Controls blocked; no automatic server action.'
        Update-Buttons
    }
})
try {
    Render-Counters
    Update-Buttons
    $script:Timer.Start()
    # Show() + Dispatcher.Run keeps the dispatcher alive while hidden to tray.
    $script:Window.Show()
    $script:Window.Add_Closed({ [Windows.Threading.Dispatcher]::CurrentDispatcher.InvokeShutdown() })
    [Windows.Threading.Dispatcher]::Run()
} finally {
    # Never call Provider Stop/Unload on monitor exit. Cancellation prevents a
    # pending Restart from issuing a later Start after the monitor was closed.
    $script:Cancelled.Value = $true
    $script:Timer.Stop()
    $script:Tray.Visible = $false
    $script:Tray.Dispose()
    $script:TrayMenu.Dispose()
    foreach ($job in @($script:PollJob, $script:ActionJob, $script:ExportJob)) {
        if ($null -ne $job) {
            if ($job.Handle.IsCompleted) { $null = Finish-Work $job }
            else { $null = $job.PowerShell.BeginStop($null, $null) }
        }
    }
    $null = $script:Pool.BeginClose($null, $null)
}
