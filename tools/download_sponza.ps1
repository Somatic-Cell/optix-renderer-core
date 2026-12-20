# Khronos glTF Sample Assets の Sponza と参照ファイルだけを取得する．
# Crytek のモデルと Alexandre Pestana 氏の PBR テクスチャを使用．
# 出典・利用条件 https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$revision = '6927e3f720516e33929f0361d564a2c075f4b3d2'
$source = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/$revision"
$assets = Join-Path (Split-Path -Parent $PSScriptRoot) 'assets'
$target = Join-Path $assets 'khronos_sponza'
if (Test-Path -LiteralPath $target) {
    Write-Host "Keeping existing directory $target"
    return
}

# 全ファイル取得後にだけ設定ファイルの参照先へ移動する．
$stage = Join-Path $assets ([guid]::NewGuid().ToString())
$folder = Join-Path $stage 'glTF'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
try {
    $model = Join-Path $folder 'Sponza.gltf'
    $url = "$source/Models/Sponza/glTF"
    Invoke-WebRequest -UseBasicParsing -Uri "$url/Sponza.gltf" -OutFile $model
    $gltf = Get-Content -LiteralPath $model -Encoding UTF8 -Raw | ConvertFrom-Json
    $files = @($gltf.buffers.uri) + @($gltf.images.uri)
    foreach ($file in ($files | Sort-Object -Unique)) {
        if ($file -notmatch '^[a-zA-Z0-9_-]+\.(bin|jpg|png)$') {
            throw "Unexpected Sponza resource $file"
        }
        Write-Host "Downloading $file"
        Invoke-WebRequest -UseBasicParsing -Uri "$url/$file" -OutFile (Join-Path $folder $file)
    }
    Invoke-WebRequest -UseBasicParsing -Uri "$source/Models/Sponza/README.md" -OutFile (Join-Path $stage 'README.md')
    $license = 'LicenseRef-CRYENGINE-Agreement.txt'
    Invoke-WebRequest -UseBasicParsing -Uri "$source/LICENSES/$license" -OutFile (Join-Path $stage $license)
    [System.IO.Directory]::Move($stage, $target)
    Write-Host "Installed Sponza in $target"
}
finally {
    if (Test-Path -LiteralPath $stage) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}