# compilar.ps1 — Compila el informe IEEE con pdflatex
# Requiere: MiKTeX o TeX Live instalado en el sistema
# Ejecutar desde la carpeta Informe_IEEE con: .\compilar.ps1

Set-Location -Path 
Write-Host "Compilando informe IEEE (pasada 1/3)..."
pdflatex -interaction=nonstopmode main.tex | Out-Null
Write-Host "Compilando (pasada 2/3 — referencias)..."
pdflatex -interaction=nonstopmode main.tex | Out-Null
Write-Host "Compilando (pasada 3/3 — final)..."
pdflatex -interaction=nonstopmode main.tex | Out-Null
if (Test-Path "main.pdf") {
    Write-Host "OK — main.pdf generado correctamente"
    Start-Process "main.pdf"
} else {
    Write-Host "ERROR — No se generó main.pdf. Revisa main.log"
}
