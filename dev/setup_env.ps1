# Crea un entorno virtual, lo activa e instala dependencias del dev/requirements.txt
param(
    [string]$venvPath = ".venv"
)
python -m venv $venvPath
$activate = Join-Path $venvPath "Scripts\Activate.ps1"
if (Test-Path $activate) {
    & $activate
    Write-Host "Entorno activado: $venvPath"
    pip install --upgrade pip
    pip install -r .\dev\requirements.txt
    Write-Host "Instalación completada."
} else {
    Write-Error "No se encontró Activate.ps1 en $venvPath\Scripts"
}
