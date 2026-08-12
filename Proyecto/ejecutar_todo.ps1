# Atajos para no escribir la ruta del interprete cada vez.
# Ejecutar desde la carpeta Proyecto:
#
#   .\ejecutar_todo.ps1 ver 3          ver el video 3 en ventana, fluido
#   .\ejecutar_todo.ps1 ver 3 rapido   igual pero YOLO a 640 px (casi el doble)
#   .\ejecutar_todo.ps1 demo 4         umbral 0.50: nombra mas gente, 2 errores
#   .\ejecutar_todo.ps1 guardar        procesa y guarda los cuatro (~45 min)
#   .\ejecutar_todo.ps1 unir           une los cuatro resultados en uno
#   .\ejecutar_todo.ps1 abrir          abre el video unido

$py = Join-Path $PSScriptRoot 'env\Scripts\python.exe'
$videos = @{ '1' = '../Videos/1.mov'; '2' = '../Videos/2.MOV'
             '3' = '../Videos/3.mov'; '4' = '../Videos/4.mp4' }
Set-Location $PSScriptRoot

if (-not (Test-Path $py)) {
  "No encuentro $py"
  "NO ejecutes 'python -m venv env' si la carpeta env ya existe: reescribe"
  "env\pyvenv.cfg y deja de cargar todo. Ver la documentacion tecnica."
  return
}

$modo = $args[0]
$n = $args[1]

switch ($modo) {

  'ver' {
    if (-not $videos.ContainsKey($n)) { "Uso: .\ejecutar_todo.ps1 ver 1|2|3|4"; break }
    $extra = @()
    if ($args[2] -eq 'rapido') { $extra = @('--imgsz', '640') }
    "Video $n en ventana.  [q] salir  [espacio] pausa  [s] captura"
    & $py src/ejecutar_completo.py --video $videos[$n] --paso 6 --fluido @extra
  }

  'demo' {
    if (-not $videos.ContainsKey($n)) { "Uso: .\ejecutar_todo.ps1 demo 1|2|3|4"; break }
    "Video $n con la re-identificacion mas permisiva (0.50)."
    & $py src/ejecutar_completo.py --video $videos[$n] --paso 6 --fluido `
          --imgsz 640 --umbral-reid 0.50
  }

  'guardar' {
    foreach ($v in '1','2','3','4') {
      "=== procesando video $v ==="
      & $py src/ejecutar_completo.py --video $videos[$v] --paso 6 --sin-ventana `
            --guardar "salidas/completo_v$v.mp4" --csv "salidas/completo_v$v.csv"
    }
  }

  'unir'  { & $py src/unir_resultados.py }

  'abrir' { Invoke-Item (Join-Path $PSScriptRoot 'salidas\sistema_completo.mp4') }

  default { "Comandos: ver <n> [rapido] | demo <n> | guardar | unir | abrir" }
}
