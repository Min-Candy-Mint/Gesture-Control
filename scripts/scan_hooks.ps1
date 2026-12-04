# Scan installed software, services and startup entries for input-hooking software.
# Read-only: queries the registry and enumerates services.

$ErrorActionPreference = "SilentlyContinue"

$uninstall = @(
    'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*'
)

$apps = Get-ItemProperty $uninstall | Where-Object { $_.DisplayName } |
        Select-Object DisplayName, Publisher
Write-Host ("installed programs scanned: {0}" -f $apps.Count)

$kw = '360|奇虎|火绒|huorong|tencent|腾讯|qq|联想|lenovo|vantage|norton|mcafee|kaspersky|卡巴|bitdefender|avast|avg|eset|nod32|windows defender|远程|remote|sunlogin|向日葵|oray|todesk|anydesk|teamviewer|vnc|radmin|parsec|input|hook|keyboard|mouse|鼠标|键盘|录屏|oCam|bandicam|obs'

$hits = $apps | Where-Object { $_.DisplayName -match $kw -or $_.Publisher -match $kw }
Write-Host "--- programs matching security / remote / input keywords ---"
if ($hits) { $hits | Format-Table -AutoSize | Out-String -Width 160 | Write-Host }
else { Write-Host "(none)" }

Write-Host "--- services matching the same keywords ---"
$svc = Get-Service | Where-Object { $_.Name -match $kw -or $_.DisplayName -match $kw }
if ($svc) { $svc | Select-Object Status, Name, DisplayName | Format-Table -AutoSize | Out-String -Width 160 | Write-Host }
else { Write-Host "(none)" }

Write-Host "--- startup entries (Run keys) ---"
foreach ($k in @('HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run',
                 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run',
                 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Run')) {
    $item = Get-Item $k
    if ($item) {
        $item.GetValueNames() | ForEach-Object {
            $v = $item.GetValue($_)
            Write-Host ("{0}  {1} = {2}" -f $k, $_, $v)
        }
    }
}

Write-Host "--- processes visible to this token ---"
Get-Process | Sort-Object ProcessName | Select-Object ProcessName, Id |
    Format-Table -AutoSize | Out-String -Width 120 | Write-Host
