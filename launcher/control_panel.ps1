# Small Windows control panel: start, stop and open the site on this computer and on the codespace.
# Uses only what Windows ships (PowerShell 5.1 + WPF). Open it with the desktop shortcut made by
#   .\launcher\install_shortcut.ps1
# Two background runspaces do the slow work and publish their state in $S; a timer on the
# window's thread draws it. Keep this file in UTF-8 with BOM: PowerShell 5.1 needs it for Arabic.
param([int]$Port = 8600)

Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase

$mutex = New-Object System.Threading.Mutex($false, "Local\osint_forensics_control_panel")
$owned = $false
try { $owned = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $owned = $true }
if (-not $owned) {
    [void][System.Windows.MessageBox]::Show("لوحة التحكم مفتوحة بالفعل.", "لوحة التحكم", "OK", "Information", "OK", "RtlReading, RightAlign")
    exit
}

$root = Split-Path $PSScriptRoot -Parent
$S = [hashtable]::Synchronized(@{
    Root = $root; Port = $Port; LocalUrl = "http://127.0.0.1:$Port"
    Log = Join-Path $root "temp_workspace\web_app.log"
    Local = "checking"; LocalNote = ""; LocalCmd = ""
    Cloud = "checking"; CloudNote = ""; CloudCmd = ""; CloudUrl = ""
})

$localWorker = {
    param($S)
    function Test-Site {
        try {
            $request = [System.Net.WebRequest]::Create("$($S.LocalUrl)/method")
            $request.Proxy = $null; $request.Timeout = 4000
            $response = $request.GetResponse(); $code = [int]$response.StatusCode; $response.Close()
            return $code -eq 200
        } catch { return $false }
    }
    # The process that listens on the port, and whether it is this site (never stop another program).
    function Get-Listener {
        $connection = Get-NetTCPConnection -LocalPort $S.Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $connection) { return $null }
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($connection.OwningProcess)"
        return @{ Id = $connection.OwningProcess; Ours = ($process.CommandLine -match "web\.app") }
    }
    $child = $null
    while ($true) {
        $command = $S.LocalCmd; $S.LocalCmd = ""
        try {
            if ($command -eq "start") {
                $S.LocalNote = "تحميل النماذج يستغرق نصف دقيقة تقريباً."
                $python = Join-Path $S.Root ".venv\Scripts\python.exe"
                if (Test-Site) { $S.LocalNote = "" }
                elseif (Get-Listener) { $S.LocalNote = "المنفذ $($S.Port) يستعمله برنامج آخر." }
                elseif (-not (Test-Path $python)) { $S.LocalNote = "لم أجد بيئة بايثون ‎.venv في مجلد المشروع." }
                else {
                    New-Item -ItemType Directory -Force (Split-Path $S.Log) | Out-Null
                    $child = Start-Process $python -ArgumentList "-m", "web.app" -WorkingDirectory $S.Root -WindowStyle Hidden -PassThru `
                        -RedirectStandardError $S.Log -RedirectStandardOutput "$($S.Log).out"
                    $deadline = (Get-Date).AddMinutes(4); $ready = $false
                    while (-not $ready -and (Get-Date) -lt $deadline -and -not $child.HasExited -and $S.LocalCmd -ne "stop") {
                        Start-Sleep -Milliseconds 700; $ready = Test-Site
                    }
                    if ($ready) { $S.LocalNote = "" }
                    elseif ($S.LocalCmd -eq "stop") { continue }
                    else { $S.LocalNote = "لم يعمل الموقع. التفاصيل في temp_workspace\web_app.log" }
                }
            }
            elseif ($command -eq "stop") {
                $listener = Get-Listener
                if ($listener -and -not $listener.Ours) { $S.LocalNote = "المنفذ $($S.Port) يستعمله برنامج آخر، فلم أوقفه." }
                else {
                    if ($listener) { & taskkill.exe /PID $listener.Id /T /F 2>&1 | Out-Null }
                    if ($child -and -not $child.HasExited) { & taskkill.exe /PID $child.Id /T /F 2>&1 | Out-Null }
                    for ($i = 0; $i -lt 20 -and (Get-Listener); $i++) { Start-Sleep -Milliseconds 300 }
                    $S.LocalNote = if (Get-Listener) { "تعذّر إيقاف الموقع." } else { "" }
                }
            }
        } catch { $S.LocalNote = "خطأ: $($_.Exception.Message)" }
        if (-not $S.LocalCmd) {
            $state = if (Test-Site) { "on" } else { "off" }
            if (-not $S.LocalCmd) { $S.Local = $state }
        }
        for ($i = 0; $i -lt 15 -and -not $S.LocalCmd; $i++) { Start-Sleep -Milliseconds 200 }
    }
}

$cloudWorker = {
    param($S)
    $script = Join-Path $S.Root ".devcontainer\codespace.ps1"
    $gh = "C:\Program Files\GitHub CLI\gh.exe"
    if (-not (Test-Path $gh)) { $gh = "gh" }
    $name = ""; $siteOk = $false
    function Get-State {
        $text = (& $gh codespace view -c $name --json state 2>$null) -join ""
        if ($LASTEXITCODE -ne 0 -or -not $text) { return "" }
        return ($text | ConvertFrom-Json).state
    }
    function Test-Site {
        try { return (Invoke-WebRequest "$($S.CloudUrl)/method" -TimeoutSec 15 -MaximumRedirection 0 -UseBasicParsing).StatusCode -eq 200 }
        catch { return $false }
    }
    while ($true) {
        $command = $S.CloudCmd; $S.CloudCmd = ""
        try {
            if (-not $name) {
                $text = (& $gh codespace list --repo mohammedswar04/osint-forensics-mas --json name 2>$null) -join ""
                if ($LASTEXITCODE -eq 0 -and $text) { $name = @($text | ConvertFrom-Json)[0].name }
                if ($name) { $S.CloudUrl = "https://$name-8501.app.github.dev" }
            }
            if ($name -and $command) {
                $S.CloudNote = if ($command -eq "start") { "يستغرق التشغيل من دقيقة إلى أربع دقائق." } else { "" }
                $output = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script $command -Codespace $name 2>&1
                $failed = $LASTEXITCODE -ne 0
                if ($command -eq "stop" -and -not $failed) {
                    for ($i = 0; $i -lt 60 -and (Get-State) -ne "Shutdown"; $i++) { Start-Sleep 3 }
                }
                $siteOk = $false
                $S.CloudNote = ""
                if ($failed) {
                    $line = $output | ForEach-Object { "$_".Trim() } | Where-Object { $_ } | Select-Object -First 1
                    $S.CloudNote = "لم ينجح الأمر: $line"
                }
            }
            $state = if ($name) { Get-State } else { "" }
            # The site is asked only until it answers once, so the panel sends it no steady traffic.
            if ($state -ne "Available") { $siteOk = $false } elseif (-not $siteOk) { $siteOk = Test-Site }
            if (-not $S.CloudCmd) {
                $S.Cloud = switch ($state) {
                    "Available" { if ($siteOk) { "on" } else { "noapp" } }
                    "Shutdown" { "off" }
                    "" { "unreachable" }
                    "ShuttingDown" { "stopping" }
                    default { "starting" }
                }
            }
        } catch { $S.Cloud = "unreachable"; $S.CloudNote = "خطأ: $($_.Exception.Message)" }
        $pause = if ($S.Cloud -in "on", "off") { 150 } else { 40 }   # 30 s when settled, else 8 s
        for ($i = 0; $i -lt $pause -and -not $S.CloudCmd; $i++) { Start-Sleep -Milliseconds 200 }
    }
}

# Colours: the site's dark theme, :root[data-theme="dark"] in web/static/css/site.css.
[xml]$xaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation" xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="لوحة تحكم الموقع" Width="480" SizeToContent="Height" ResizeMode="CanMinimize" FlowDirection="RightToLeft"
        WindowStartupLocation="CenterScreen" Background="#07122B" FontFamily="IBM Plex Sans Arabic, Segoe UI" FontSize="14" Foreground="#E8ECF7">
  <Window.Resources>
    <Style TargetType="Button">
      <Setter Property="Height" Value="38"/><Setter Property="MinWidth" Value="92"/><Setter Property="Margin" Value="0,0,8,0"/>
      <Setter Property="Background" Value="Transparent"/><Setter Property="Foreground" Value="#E8ECF7"/><Setter Property="BorderBrush" Value="#56638A"/><Setter Property="Cursor" Value="Hand"/><Setter Property="FocusVisualStyle" Value="{x:Null}"/>
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
        <Border x:Name="b" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="1" CornerRadius="19" Padding="14,0">
          <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/></Border>
        <ControlTemplate.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="b" Property="BorderBrush" Value="#FF8A3D"/></Trigger>
          <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="b" Property="BorderThickness" Value="2"/><Setter TargetName="b" Property="BorderBrush" Value="#E8ECF7"/></Trigger>
          <Trigger Property="IsEnabled" Value="False"><Setter Property="Opacity" Value="0.4"/></Trigger>
        </ControlTemplate.Triggers></ControlTemplate></Setter.Value></Setter>
    </Style>
    <Style x:Key="Main" TargetType="Button" BasedOn="{StaticResource {x:Type Button}}">
      <Setter Property="Background" Value="#FF8A3D"/><Setter Property="BorderBrush" Value="#FF8A3D"/><Setter Property="Foreground" Value="#07122B"/><Setter Property="FontWeight" Value="SemiBold"/></Style>
    <Style x:Key="Card" TargetType="Border">
      <Setter Property="Background" Value="#0D1A3A"/><Setter Property="BorderBrush" Value="#293553"/><Setter Property="BorderThickness" Value="1"/>
      <Setter Property="CornerRadius" Value="8"/><Setter Property="Padding" Value="18"/><Setter Property="Margin" Value="0,0,0,14"/></Style>
  </Window.Resources>
  <Grid>
  <StackPanel x:Name="Cards" Margin="18,18,18,4">
    <Border Style="{StaticResource Card}"><StackPanel>
      <TextBlock Text="على هذا الجهاز" FontSize="18" FontWeight="SemiBold"/>
      <StackPanel Orientation="Horizontal" Margin="0,6,0,0">
        <Ellipse x:Name="LocalDot" Width="11" Height="11" Margin="0,2,8,0"/><TextBlock x:Name="LocalState"/></StackPanel>
      <TextBlock x:Name="LocalNote" TextWrapping="Wrap" Foreground="#93A0C4" FontSize="13" Margin="0,4,0,0"/>
      <StackPanel Orientation="Horizontal" Margin="0,14,0,0">
        <Button x:Name="LocalStart" Content="تشغيل" Style="{StaticResource Main}"/><Button x:Name="LocalStop" Content="إطفاء"/>
        <Button x:Name="LocalOpen" Content="فتح الموقع"/></StackPanel>
    </StackPanel></Border>
    <Border Style="{StaticResource Card}"><StackPanel>
      <TextBlock Text="على الكودسبيس" FontSize="18" FontWeight="SemiBold"/>
      <StackPanel Orientation="Horizontal" Margin="0,6,0,0">
        <Ellipse x:Name="CloudDot" Width="11" Height="11" Margin="0,2,8,0"/><TextBlock x:Name="CloudState"/></StackPanel>
      <TextBlock x:Name="CloudNote" TextWrapping="Wrap" Foreground="#93A0C4" FontSize="13" Margin="0,4,0,0"/>
      <StackPanel Orientation="Horizontal" Margin="0,14,0,0">
        <Button x:Name="CloudStart" Content="تشغيل" Style="{StaticResource Main}"/><Button x:Name="CloudStop" Content="إطفاء"/>
        <Button x:Name="CloudOpen" Content="فتح الموقع"/><Button x:Name="CloudCopy" Content="نسخ الرابط"/></StackPanel>
    </StackPanel></Border>
  </StackPanel>
  <Grid x:Name="Confirm" Background="#D907122B" Visibility="Collapsed">
    <Border Style="{StaticResource Card}" BorderBrush="#56638A" Margin="36,0" VerticalAlignment="Center"><StackPanel>
      <TextBlock x:Name="ConfirmTitle" FontSize="18" FontWeight="SemiBold"/>
      <TextBlock Text="سيتوقف أي تحليل جارٍ ولن تُحفظ نتيجته." TextWrapping="Wrap" Foreground="#93A0C4" Margin="0,6,0,0"/>
      <StackPanel Orientation="Horizontal" Margin="0,16,0,0">
        <Button x:Name="ConfirmYes" Content="إطفاء" Style="{StaticResource Main}"/><Button x:Name="ConfirmNo" Content="تراجع"/></StackPanel>
    </StackPanel></Border>
  </Grid>
  </Grid>
</Window>
'@
$window = [System.Windows.Markup.XamlReader]::Load((New-Object System.Xml.XmlNodeReader $xaml))
$icon = Join-Path $PSScriptRoot "icon.ico"
if (Test-Path $icon) { $window.Icon = [System.Windows.Media.Imaging.BitmapFrame]::Create([Uri]$icon) }
$ui = @{}
foreach ($side in "Local", "Cloud") {
    foreach ($part in "Dot", "State", "Note", "Start", "Stop", "Open") { $ui["$side$part"] = $window.FindName("$side$part") }
}
foreach ($name in "CloudCopy", "Cards", "Confirm", "ConfirmTitle", "ConfirmYes", "ConfirmNo") { $ui[$name] = $window.FindName($name) }

$labels = @{
    checking = "جارٍ معرفة الحالة…"; on = "يعمل"; off = "مطفأ"; starting = "جارٍ التشغيل…"; stopping = "جارٍ الإطفاء…"
    noapp = "الكودسبيس يعمل، لكن الموقع لا يجيب بعد"; unreachable = "تعذّر الوصول إلى الكودسبيس"
}
$colors = @{ on = "#2FE39A"; off = "#93A0C4"; noapp = "#FFB547"; unreachable = "#FF4D5E" }
$brushes = New-Object System.Windows.Media.BrushConverter

function Update-View {
    foreach ($side in "Local", "Cloud") {
        $state = $S[$side]
        $ui["${side}State"].Text = $labels[$state]
        $color = if ($colors[$state]) { $colors[$state] } else { "#FFB547" }
        $ui["${side}Dot"].Fill = $brushes.ConvertFromString($color)
        $note = $S["${side}Note"]
        if (-not $note -and $side -eq "Cloud") {
            if ($state -in "on", "noapp") { $note = "يستهلك من ساعاتك المجانية ما دام يعمل؛ أطفئه عند الانتهاء." }
            elseif ($state -eq "unreachable") { $note = "تحقق من الإنترنت ومن تسجيل الدخول في GitHub CLI." }
        }
        $ui["${side}Note"].Text = $note
        $ui["${side}Note"].Visibility = if ($note) { "Visible" } else { "Collapsed" }
        $ui["${side}Start"].IsEnabled = $state -in "off", "noapp"
        # A start on this computer can be cancelled; the codespace must finish starting first.
        $ui["${side}Stop"].IsEnabled = ($state -in "on", "noapp") -or ($side -eq "Local" -and $state -eq "starting")
        $ui["${side}Open"].IsEnabled = $state -eq "on"
    }
    $ui.CloudCopy.IsEnabled = [bool]$S.CloudUrl
}
function Send-Command([string]$side, [string]$command) {
    $S["${side}Note"] = ""
    $S["${side}Cmd"] = $command   # before the state: the worker only writes a state while no command waits
    $S[$side] = if ($command -eq "start") { "starting" } else { "stopping" }
    Update-View
}
# Stopping loses a running analysis, so it is confirmed; cancelling a start is not.
$pending = @{ Side = "" }
function Request-Stop([string]$side) {
    if ($S[$side] -eq "starting") { Send-Command $side "stop"; return }
    $pending.Side = $side
    $ui.ConfirmTitle.Text = if ($side -eq "Local") { "إطفاء الموقع على هذا الجهاز؟" } else { "إطفاء الكودسبيس؟" }
    $ui.Cards.IsEnabled = $false; $ui.Confirm.Visibility = "Visible"; [void]$ui.ConfirmNo.Focus()
}
function Close-Confirm { $ui.Confirm.Visibility = "Collapsed"; $ui.Cards.IsEnabled = $true }
$ui.ConfirmYes.Add_Click({ Close-Confirm; Send-Command $pending.Side "stop" })
$ui.ConfirmNo.Add_Click({ Close-Confirm })
# Not IsCancel: in a window opened with ShowDialog that button closes the whole window.
$ui.Confirm.Add_KeyDown({ if ($_.Key -eq "Escape") { Close-Confirm } })
$ui.LocalStart.Add_Click({ Send-Command "Local" "start" })
$ui.LocalStop.Add_Click({ Request-Stop "Local" })
$ui.LocalOpen.Add_Click({ Start-Process $S.LocalUrl })
$ui.CloudStart.Add_Click({ Send-Command "Cloud" "start" })
$ui.CloudStop.Add_Click({ Request-Stop "Cloud" })
$ui.CloudOpen.Add_Click({ Start-Process $S.CloudUrl })
$ui.CloudCopy.Add_Click({ try { [System.Windows.Clipboard]::SetText($S.CloudUrl) } catch { $S.CloudNote = "تعذّر النسخ، حاول مرة أخرى." } })

# Title bar in the same colours (Windows 11; older versions ignore it and keep their own).
Add-Type -Namespace Panel -Name Dwm -MemberDefinition '[DllImport("dwmapi.dll")] public static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);'
$window.Add_SourceInitialized({
    $handle = (New-Object System.Windows.Interop.WindowInteropHelper $window).Handle
    # 20 = dark buttons, 35 = caption colour, 36 = caption text; colours are 0x00BBGGRR.
    foreach ($pair in @(20, 1), @(35, 0x2B1207), @(36, 0xF7ECE8)) {
        $value = [int]$pair[1]; [void][Panel.Dwm]::DwmSetWindowAttribute($handle, $pair[0], [ref]$value, 4)
    }
})

# The site reads these from its environment, as in .claude/launch.json.
$env:PYTHONUTF8 = "1"; $env:WEB_PORT = "$Port"
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = "1" }

foreach ($worker in $localWorker, $cloudWorker) {
    $shell = [powershell]::Create()
    [void]$shell.AddScript($worker.ToString()).AddArgument($S)
    [void]$shell.BeginInvoke()
}
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(300)
$timer.Add_Tick({ Update-View })
$timer.Start()
$window.Add_Loaded({ Update-View; $window.WindowState = "Normal"; [void]$window.Activate() })
[void]$window.ShowDialog()
# The site keeps running after the panel closes; only the workers end here.
[Environment]::Exit(0)
