# List running services whose binary lives outside C:\Windows (third-party candidates).
$ErrorActionPreference = "SilentlyContinue"
$rows = @()
foreach ($s in Get-Service | Where-Object { $_.Status -eq 'Running' }) {
    $p = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\$($s.Name)" -Name ImagePath).ImagePath
    if (-not $p) { continue }
    $exe = $p.Trim('"').Split(' ')[0]
    if ($exe -notmatch '^[A-Za-z]:\\Windows') {
        $rows += [pscustomobject]@{ Service = $s.Name; Display = $s.DisplayName; Path = $p }
    }
}
$rows | Sort-Object Service | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
Write-Host ("third-party running services: {0}" -f $rows.Count)
