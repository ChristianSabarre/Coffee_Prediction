param([string]$src, [string]$dst)
$app = New-Object -ComObject Word.Application; $app.Visible = $false
$doc = $app.Documents.Open($src, $false, $true)
$doc.Fields.Update() | Out-Null
$doc.SaveAs([ref]$dst, [ref]17)
"pages: " + $doc.ComputeStatistics(2)
$doc.Close($false); $app.Quit()
