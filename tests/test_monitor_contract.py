"""Source-contract smoke only; does NOT verify WPF/GUI or Windows runtime behavior.

The Windows check_monitor.ps1 exercises real WPF controls and extracted production
Save/Apply handlers with worker/HTTP leaf fixtures. Live transport, tray, backend
identity/busy handling and responsiveness require separate Windows tests.
"""
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "Monitor.ps1").read_text(encoding="utf-8-sig")
MATCH = re.search(r"(?ms)^\[xml\]\$xaml = @'\n(.*?)\n'@", SOURCE)
# This XML is our checked-in XAML literal, not external/user-controlled XML.
XAML = MATCH.group(1) if MATCH else ""
X = "{http://schemas.microsoft.com/winfx/2006/xaml}"
WPF = "{http://schemas.microsoft.com/winfx/2006/xaml/presentation}"


class MonitorSourceContract(unittest.TestCase):
    """Check declared source invariants, never claim these exercise the GUI."""

    def test_selected_model_control_and_devicewide_gpu_contract(self):
        tree = ET.fromstring(XAML)
        named = {node.attrib[X + 'Name']: node for node in tree.iter() if X + 'Name' in node.attrib}
        for name in ('LoadButton', 'ModelSelector', 'SelectedModelNote', 'GpuMemory'):
            self.assertIn(name, named)
            self.assertEqual(named[name].attrib['AutomationProperties.AutomationId'], name)
        self.assertIn("Begin-Control 'Load'", SOURCE)
        self.assertIn("Invoke-Provider 'Load'", SOURCE)
        self.assertIn("Quote-NativeArgument $model", SOURCE)
        self.assertIn("@('loaded_model')", SOURCE)
        self.assertIn("@('catalog')", SOURCE)
        self.assertIn("@('retry_after_seconds')", SOURCE)
        self.assertIn('device-wide; not model attribution', SOURCE)
        for field in ('total_mib', 'used_mib', 'free_mib', 'age_seconds'):
            self.assertIn(field, SOURCE)
        self.assertIn("$busy", SOURCE)
        self.assertIn("$cooldown", SOURCE)

    def test_context_save_selected_model_editor_and_worker_contract(self):
        tree = ET.fromstring(XAML)
        named = {node.attrib[X + 'Name']: node for node in tree.iter() if X + 'Name' in node.attrib}
        for name in ('ContextInput', 'SaveContextButton', 'ContextStatus'):
            self.assertIn(name, named)
            self.assertEqual(named[name].attrib['AutomationProperties.AutomationId'], name)
        self.assertEqual(named['ContextInput'].tag, WPF + 'TextBox')
        self.assertIn('total context', XAML.lower())
        self.assertIn("Begin-Control 'Context'", SOURCE)
        self.assertIn("Read-LocalJson '/admin/context' $payload", SOURCE)
        for field in ('context_size', 'runtime_context_size', 'context_editable',
                      'context_min', 'context_max', 'context_qualification', 'expected_context_size'):
            self.assertIn(field, SOURCE)
        editor = SOURCE[SOURCE.index('function Update-ContextEditor'):SOURCE.index('function Update-ControlModels')]
        self.assertIn('IsKeyboardFocusWithin', editor)
        self.assertIn('$script:ContextDirty', editor)
        self.assertIn('$script:ContextModel -cne $model', editor)
        self.assertIn('[int]::TryParse', SOURCE)
        self.assertIn('[Globalization.NumberStyles]::None', SOURCE)
        self.assertIn("'^[0-9]+$'", SOURCE)
        handler = SOURCE[SOURCE.index('function Begin-Control'):SOURCE.index('$script:UI.StartButton.Add_Click')]
        self.assertIn('$script:UI.SaveContextButton.IsEnabled', handler)
        self.assertIn('model=[string]$selected', handler)
        self.assertIn('context_size=[int]$context', handler)
        self.assertIn('expected_context_size=[int]$script:ContextExpected', handler)
        self.assertIn('control_operation', SOURCE)
        self.assertIn('Saving is not qualification', XAML)
        self.assertIn('none verified (unloaded / not ready)', editor)
        self.assertNotIn('Read-only monitor settings.', XAML)

    def test_windows_acceptance_extracts_actual_save_handler_and_transport_seam(self):
        acceptance = (ROOT / 'tools/check_monitor.ps1').read_text(encoding='utf-8-sig')
        for marker in ("'Begin-Control'", "'$script:UI.SaveContextButton.Add_Click('",
                       "'$script:UI.ContextInput.Add_TextChanged('",
                       "function Start-Work", '171000', 'expected_context_size',
                       "'/admin/context'", 'FixtureWorker', 'Read-LocalJson',
                       'RaiseEvent', 'queued_requests', 'control_operation',
                       'context_editable', 'ContextDirty'):
            self.assertIn(marker, acceptance)
        self.assertIn('No real HTTP', acceptance)
        self.assertIn('NOT VERIFIED HERE', acceptance)

    def test_xaml_is_well_formed_and_resources_are_local(self):
        tree = ET.fromstring(XAML)
        self.assertEqual(tree.attrib["Title"], "Local Inference Monitor")
        keys = {node.attrib[X + "Key"] for node in tree.iter() if X + "Key" in node.attrib}
        references = set(re.findall(r"\{StaticResource ([^}]+)\}", XAML))
        self.assertLessEqual(references, keys)
        self.assertTrue(tree.find(".//" + WPF + "ScrollViewer") is not None)
        self.assertIn("WorkArea", SOURCE)

    def test_names_and_automation_contract(self):
        tree = ET.fromstring(XAML)
        named = {node.attrib[X + "Name"]: node for node in tree.iter() if X + "Name" in node.attrib}
        names = [node.attrib[X + "Name"] for node in tree.iter() if X + "Name" in node.attrib]
        self.assertEqual(len(names), len(set(names)))
        required = {
            "StartButton": "Start listener", "StopButton": "Stop listener",
            "RestartButton": "Restart listener", "UnloadButton": "Unload model",
            "LogsButton": "Open logs", "ExportButton": "Export metrics",
            "ExitButton": "Exit monitor", "ScopeFilter": "Counter scope",
            "ModelFilter": "Model filter", "RecentTable": "Recent request metadata",
        }
        for name, accessible in required.items():
            with self.subTest(name=name):
                self.assertEqual(named[name].attrib["AutomationProperties.Name"], accessible)
                self.assertEqual(named[name].attrib["AutomationProperties.AutomationId"], name)
        for name in ("PromptTokens", "CachedTokens", "PrefillTokens", "GeneratedTokens",
                     "ReasoningTokens", "RequestCounts", "PrefillRate", "DecodeRate", "Ttft"):
            self.assertEqual(named[name].attrib["AutomationProperties.AutomationId"], name)
            self.assertEqual(named[name].attrib["Text"], "\u2014")
        ui = re.search(r"foreach \(\$name in @\((.*?)\)\) \{\n    \$script:UI", SOURCE, re.S)
        self.assertIsNotNone(ui)
        assert ui is not None
        looked_up = set(re.findall(r"'([^']+)'", ui.group(1)))
        self.assertLessEqual(looked_up, set(named))
        self.assertEqual(set(re.findall(r"\$script:UI\.([A-Za-z]+)", SOURCE)) - looked_up, set())

    def test_declared_safety_boundaries(self):
        for forbidden in ("Invoke-Expression", "Stop-Process", "taskkill", "/v1/chat", "/v1/completions"):
            self.assertNotIn(forbidden.lower(), SOURCE.lower())
        self.assertEqual(re.findall(r"/admin/[A-Za-z_/-]+", SOURCE), ['/admin/context'])
        save = SOURCE[SOURCE.index("if ($operation -eq 'Context')"):
                      SOURCE.index("} elseif ($operation -eq 'Start')")]
        self.assertNotIn('Invoke-Provider', save)
        self.assertEqual(save.count('Get-VerifiedStatus'), 2)
        self.assertIn("Field $confirmed 'controller_pid'", save)
        self.assertIn("Field $saved 'context_size'", save)
        for guard in ("GetFinalPathNameByHandle", "ToLowerInvariant()", "SHA256",
                      "Assert-Identity", "AllowAutoRedirect = $false", "$request.Proxy = $null",
                      "$request.Timeout = 2000", "$request.ReadWriteTimeout = 2000",
                      "$text.Length -gt 2097152", "Get-VerifiedStatus"):
            self.assertIn(guard, SOURCE)
        self.assertIn("param([string]$Python = 'python')", SOURCE)
        self.assertIn("-NoProfile -NonInteractive -File", SOURCE)
        self.assertIn("Quote-NativeArgument $python", SOURCE)
        self.assertIn("$info.UseShellExecute = $false", SOURCE)
        self.assertIn("$verb -notin @('Start','Stop','Status','Unload','Load')", SOURCE)
        restart_start = SOURCE.index("if ($operation -eq 'Restart')")
        restart = SOURCE[restart_start:SOURCE.index("return [pscustomobject]@{Kind='ActionOK'", restart_start)]
        self.assertLess(restart.index("Invoke-Provider 'Stop'"), restart.index("Invoke-Provider 'Start'"))
        self.assertIn("if (-not $gone) { throw", restart)
        shutdown = SOURCE[SOURCE.rindex("} finally {"):]
        self.assertNotIn("Invoke-Provider", shutdown)
        self.assertIn("$script:Tray.Dispose()", shutdown)
        self.assertIn("$script:Timer.Stop()", shutdown)

    def test_async_and_telemetry_contract(self):
        for declaration in ("CreateRunspacePool", ".BeginInvoke()", ".Handle.IsCompleted",
                            ".AddArgument($script:Root)", ".AddArgument($python)",
                            "DispatcherTimer", "SaveFileDialog", "Export-Csv"):
            self.assertIn(declaration.lower(), SOURCE.lower())
        for field in ("session", "lifetime", "models", "recent", "prompt_tokens", "cached_tokens",
                      "prefill_tokens", "generated_tokens", "reasoning_tokens", "ttft_s"):
            self.assertIn(field, SOURCE)
        safe_recent = SOURCE[SOURCE.index("function New-SafeRecent") : SOURCE.index("function Render-Counters")]
        self.assertNotIn("'message'", safe_recent)
        self.assertNotIn("'prompt'", safe_recent)
        self.assertIn("$rows.Count -ge 100", SOURCE)
        self.assertIn("Rates use backend-measured stage tokens / stage time", XAML)
        self.assertIn("End-to-end TTFT", XAML)
        self.assertIn("Missing telemetry is shown as unknown, never zero", XAML)
        self.assertIn("[string][char]0x2014", SOURCE)


if __name__ == "__main__":
    unittest.main()
