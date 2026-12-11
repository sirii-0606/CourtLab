param(
    [string]$Destination = (Join-Path $PSScriptRoot '../data/f3set-tennis')
)

$ErrorActionPreference = 'Stop'
$revision = '04c6013d0aab13a3f92be58aed958becbcac392d'
$source = "https://raw.githubusercontent.com/F3Set/F3Set/$revision/data/f3set-tennis"
$destinationPath = (New-Item -ItemType Directory -Force -Path $Destination).FullName

foreach ($name in 'train.json', 'val.json', 'test.json', 'elements.txt', 'events.txt', 'videos.csv', 'README.md') {
    $target = Join-Path $destinationPath $name
    $pending = "$target.part"
    Invoke-WebRequest "$source/$name" -OutFile $pending -TimeoutSec 90
    Move-Item -LiteralPath $pending -Destination $target -Force
}

Set-Content -LiteralPath (Join-Path $destinationPath 'revision.txt') -Value $revision
