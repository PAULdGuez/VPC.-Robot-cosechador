"""Simulador del motor, bloque 1: el REPORTE (SM8b, SM8c, SM10a, SM10b, SM10c; la salida de SM14 por la línea de comandos).

Las páginas se generan de verdad (matplotlib en Agg) y se leen como texto: lo que se afirma es lo que la persona vería.
"""
import base64
import os
import re
import subprocess
import sys

import pytest
import yaml

from cosechador.movimiento.programa import CARPETA_PROGRAMAS
from cosechador.movimiento.trayectorias import Paso, plan_ir_y_volver, tramo_articular
from cosechador.robot import cargar_robot
import ast

from cosechador.hardware.motor import guardia_con_motor
from cosechador.simular import (CODIGO_ARGUMENTOS, CODIGO_INESTABLE, LEYENDA, generar, main, origen_mas_debil, pagina,
                                simular)
from helpers_simulador import Reloj
from helpers_guardia import CARPETA_REPO
from helpers_simulador import ESCENARIOS, datos_del_robot, robot_de

ROBOT = cargar_robot()
HOME = ROBOT.postura_home
PUNTO = (500, 300, 1200)
PUNTO_CERCANO = (50, 30, 1090)           # A ~35 mm DE HOME: LOS ESCALONES DE LA ORDEN SON CHICOS
MOTORES_DEMO = ("holgado", "sin_par", "lento")


def sin_etiquetas(contenido):
    """El texto que ve la persona: sin las figuras incrustadas ni las etiquetas."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"base64,[A-Za-z0-9+/=]+", "", contenido)))


def plan_corto(robot, a):
    return [Paso(servos=p.servos) for p in tramo_articular(robot, robot.postura_home, a)]


def todos_medidos(datos):
    """Cambia a «medido» el origen de cada dato del archivo (para ver qué origen hereda el reporte)."""
    for seccion in ("masas", "motores", "simulacion"):
        pila = [datos[seccion]]
        while pila:
            nodo = pila.pop()
            if isinstance(nodo, dict):
                if "origen" in nodo:
                    nodo["origen"] = "medido"
                pila.extend(nodo.values())
    return datos


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM8b %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm08b_el_reporte_hereda_el_origen_mas_debil():
    esc = "ligero_motor_en_la_base"
    # EL ARCHIVO ENTREGADO: TODO ES SUPUESTO
    assert origen_mas_debil(ROBOT, ("holgado",) * 3, esc)[0] == "supuesto"
    # TODO MEDIDO MENOS UN DATO, QUE ES «fuente»: EL REPORTE DEBE DECIR «fuente» Y CUÁL DATO
    datos = todos_medidos(datos_del_robot())
    robot = robot_de(datos)
    assert origen_mas_debil(robot, ("holgado",) * 3, esc)[0] == "medido"
    datos["motores"]["holgado"]["retraso_s"].update(origen="fuente", nota="hoja de datos de prueba")
    robot = robot_de(datos)
    origen, dato, nota = origen_mas_debil(robot, ("holgado",) * 3, esc)
    assert (origen, dato, nota) == ("fuente", "motores.holgado.retraso_s", "hoja de datos de prueba")
    plan = plan_corto(robot, (90.0, 46.0, 46.0))
    texto = sin_etiquetas(pagina(robot, "prueba", [simular(robot, plan, ("holgado",) * 3, esc)]))
    assert "Origen más débil del que depende fuente (motores.holgado.retraso_s: hoja de datos de prueba)" in texto
    # EL ORIGEN DE UN MOTOR QUE NO SE USÓ NO CUENTA; EL DE UN DATO DE MASA DEL ESCENARIO CORRIDO, SÍ
    datos["masas"][esc]["fruto_kg"]["origen"] = "supuesto"
    assert origen_mas_debil(robot_de(datos), ("holgado",) * 3, esc)[:2] == ("supuesto", f"masas.{esc}.fruto_kg")
    assert origen_mas_debil(robot_de(datos), ("holgado",) * 3, "pesado")[0] == "fuente"
    datos["motores"]["sg90"]["par_max_nm"]["origen"] = "supuesto"
    assert origen_mas_debil(robot_de(datos), ("holgado",) * 3, "pesado")[0] == "fuente"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM8c %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm08c_el_reporte_trae_los_tres_escenarios(tmp_path):
    assert tuple(ROBOT.masas) == ESCENARIOS
    corridas, contenido = generar(ROBOT, ["holgado"], plan_corto(ROBOT, (90.0, 46.0, 46.0)), "prueba")
    assert [c.escenario for c in corridas] == list(ESCENARIOS)
    texto = sin_etiquetas(contenido)
    for esc in ESCENARIOS:
        assert f"Escenario de masas: {esc}" in texto
    assert contenido.count("data:image/png;base64,") == 3          # UNA GRÁFICA POR ESCENARIO
    # POR LA LÍNEA DE COMANDOS, CON EL ARCHIVO ENTREGADO, IGUAL
    salida = tmp_path / "p.html"
    assert main(["--motor", "holgado", "--punto", "500,300,1200", "--salida", str(salida)]) == 0
    assert sin_etiquetas(salida.read_text(encoding="utf-8")).count("Escenario de masas:") == 3


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM10a %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm10a_una_orden_un_reporte(tmp_path):
    salida = tmp_path / "simulacion.html"
    entorno = dict(os.environ, MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1")
    una_orden = subprocess.run([sys.executable, "-m", "cosechador.simular", "--motor", ",".join(MOTORES_DEMO),
                                "--punto", "500,300,1200", "--salida", str(salida)],
                               cwd=CARPETA_REPO, env=entorno, capture_output=True, text=True, timeout=300)
    assert una_orden.returncode == 0, una_orden.stderr
    contenido = salida.read_text(encoding="utf-8")
    assert contenido.count("<img ") == 9 and LEYENDA in contenido        # TRES MOTORES × TRES ESCENARIOS, CADA UNO CON SU GRÁFICA
    for figura in re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", contenido):
        png = base64.b64decode(figura)
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20_000, "la figura debe ser un PNG con contenido"
    texto = sin_etiquetas(contenido)
    for motor in MOTORES_DEMO:
        assert f"Motor: {motor}" in texto
    for pedazo in ("Error máximo de la punta", "Error final de la punta", "Qué motor llegó a su tope", "mm", "ordenado contra simulado"):
        assert pedazo in contenido or pedazo in texto, pedazo
    assert "hombro: topó en par" in texto                                 # sin_par, escenario pesado
    assert not re.search(r"""(src|href)=["']https?://""", contenido), "la página debe ser autocontenida"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM10b %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _veredicto(contenido):
    fila = re.search(r"Veredicto contra R1 \(40 mm\) ([^<]*?) de 40 mm", sin_etiquetas(contenido))
    assert fila, "la página debe traer el veredicto contra R1 y el umbral"
    return fila.group(1)


def test_sm10b_el_reporte_dice_si_cumple_r1():
    esc = "ligero_motor_en_la_base"
    cercano = plan_ir_y_volver(ROBOT, HOME, PUNTO_CERCANO)        # UN MOVIMIENTO DE VERDAD: SALE DE HOME, VA AL PUNTO Y VUELVE
    suave = simular(ROBOT, cercano, ("holgado",) * 3, esc)
    assert len(suave.ordenes) > 30 and suave.escalon_max_mm > 5, "control: el caso «Cumple» debe ser un movimiento de verdad"
    duro = simular(ROBOT, plan_ir_y_volver(ROBOT, HOME, PUNTO), ("sin_par",) * 3, "pesado")
    assert suave.cumple and not duro.cumple
    assert suave.error_max_mm <= 40 < duro.error_max_mm
    assert _veredicto(pagina(ROBOT, "suave", [suave])).startswith("Cumple: error máximo")
    assert _veredicto(pagina(ROBOT, "duro", [duro])).startswith("No cumple: error máximo")
    # EL UMBRAL ES UN DATO DEL ARCHIVO: CON 5 mm LA MISMA CORRIDA SUAVE YA NO CUMPLE, Y LA PÁGINA LO DICE CON ESE UMBRAL
    datos = datos_del_robot()
    datos["simulacion"]["umbral_punta_mm"] = 5
    estricto = robot_de(datos)
    de_nuevo = simular(estricto, cercano, ("holgado",) * 3, esc)
    assert not de_nuevo.cumple and "Veredicto contra R1 (5 mm) No cumple" in sin_etiquetas(pagina(estricto, "estricto", [de_nuevo]))


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM10c %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm10c_se_simula_punto_cosecha_o_programa(tmp_path):
    casos = {
        "punto": (["--punto", "500,300,1200"], "ir al punto (500, 300, 1200) mm y volver a HOME"),
        "cosecha": (["--cosecha"], "cosecha de demostración"),
        "programa": (["--programa", os.path.join(CARPETA_PROGRAMAS, "demo-cosecha.yaml")], "programa «Demo de cosecha»"),
    }
    paginas = {}
    for nombre, (argumentos, descripcion) in casos.items():
        salida = tmp_path / f"{nombre}.html"
        assert main(["--motor", "holgado", *argumentos, "--salida", str(salida)]) == 0, nombre
        paginas[nombre] = sin_etiquetas(salida.read_text(encoding="utf-8"))
        assert descripcion in paginas[nombre], (nombre, paginas[nombre][:300])
    assert len({paginas[n] for n in paginas}) == 3                       # SON TRES CORRIDAS DISTINTAS
    # LO QUE NO SE PUEDE SIMULAR SE DICE Y NO DEJA PÁGINA
    for argumentos in (["--punto", "5000,0,0"], ["--programa", str(tmp_path / "no-existe.yaml")],
                       ["--motor", "no_hay", "--punto", "500,300,1200"]):
        salida = tmp_path / "nada.html"
        completo = argumentos if "--motor" in argumentos else ["--motor", "holgado", *argumentos]
        assert main([*completo, "--salida", str(salida)]) == CODIGO_ARGUMENTOS
        assert not salida.exists()


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM14, POR LA LÍNEA DE COMANDOS %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm14_si_es_inestable_no_deja_pagina(tmp_path, capsys):
    datos = datos_del_robot()
    datos["simulacion"]["paso_ms"] = 50                                   # PASO DE CÁLCULO DEMASIADO GRUESO PARA EL LAZO
    archivo = tmp_path / "robot.yaml"
    archivo.write_text(yaml.safe_dump(datos, allow_unicode=True, sort_keys=False), encoding="utf-8")
    salida = tmp_path / "no.html"
    codigo = main(["--robot", str(archivo), "--motor", "holgado", "--punto", "500,300,1200", "--salida", str(salida)])
    assert codigo == CODIGO_INESTABLE
    assert not salida.exists()
    mensaje = capsys.readouterr().err
    assert "inestable" in mensaje and "demasiado grueso" in mensaje


def test_f3_inestable_a_media_corrida_por_la_linea_de_comandos(tmp_path, monkeypatch, capsys):
    """Dentro de un `write` la guardia convierte el fallo en una negativa: el reporte debe decir que la simulación se detuvo,
    salir con 3 y no dejar página (no «la guardia negó una orden», con 2)."""
    from cosechador.hardware import motor
    original, cuenta = motor.ESP32ConMotor._un_paso, {"n": 0}

    def se_sale_de_control(self, paso):
        cuenta["n"] += 1
        if cuenta["n"] > 800:
            raise motor.SimulacionInestable("se salió de control a media corrida")
        return original(self, paso)

    monkeypatch.setattr(motor.ESP32ConMotor, "_un_paso", se_sale_de_control)
    salida = tmp_path / "no.html"
    assert main(["--motor", "holgado", "--punto", "500,300,1200", "--salida", str(salida)]) == CODIGO_INESTABLE
    error = capsys.readouterr().err
    assert "se detuvo" in error and "a media corrida" in error and "negó" not in error
    assert not salida.exists()


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F7: EL REPORTE NO TIENE UNA PLACA A LA QUE SE LE PUEDA ESCRIBIR %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_f7_la_lectura_solo_deja_leer():
    guardia, lectura = guardia_con_motor(ROBOT, Reloj(), motores=("holgado",) * 3)
    assert not hasattr(lectura, "write") and not hasattr(lectura, "leer_respuestas")
    for nombre in ("traza", "ordenes", "tiempo_tope_par", "tiempo_tope_vel", "en_tope", "velocidades", "hora_simulada",
                   "filas_tiradas", "topo", "postura", "avanzar_hasta"):
        assert hasattr(lectura, nombre), nombre                                   # LO QUE EL REPORTE NECESITA, SÍ
    with pytest.raises(AttributeError):
        lectura.ordenes = []                                                       # Y NO SE LE PUEDE CAMBIAR NADA
    # NINGUNA LLAMADA `.write(` EN simular.py: LA PÁGINA SE ESCRIBE CON Path.write_text
    arbol = ast.parse(open(os.path.join(CARPETA_REPO, "cosechador", "simular.py"), encoding="utf-8").read())
    escrituras = [ast.unparse(n.func) for n in ast.walk(arbol) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and n.func.attr == "write"]
    assert escrituras == []


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F9: EL REPORTE HONESTO %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_f9a_supuestos_y_limites():
    corrida = simular(ROBOT, plan_ir_y_volver(ROBOT, HOME, PUNTO_CERCANO), ("ak80_64",) * 3, "pesado")
    texto = sin_etiquetas(pagina(ROBOT, "prueba", [corrida]))
    seccion = texto[texto.index("Supuestos y límites"):texto.index("Datos usados y su origen")]
    for frase in ("en escalones", "IGUAL para todos los motores", "frecuencia 10 Hz", "amortiguamiento 1", "tiempo integral 0.25 s",
                  "topes mecánicos son ideales y aguantan cualquier carga", "tope de velocidad del motor frena sin costo",
                  "par es de pico: aquí se usa como si fuera sostenido"):
        assert frase in seccion, frase
    # SI LA NOTA NO DICE «PICO», NO SE DICE
    sin_pico = sin_etiquetas(pagina(ROBOT, "prueba", [simular(ROBOT, plan_ir_y_volver(ROBOT, HOME, PUNTO_CERCANO), ("holgado",) * 3, "pesado")]))
    assert "es de pico" not in sin_pico


def test_f9b_escalon_y_error_contra_la_trayectoria():
    c = simular(ROBOT, plan_ir_y_volver(ROBOT, HOME, PUNTO), ("holgado",) * 3, "ligero_motor_en_la_base")
    assert c.escalon_max_mm > 5 and c.error_trayectoria_max_mm > 0
    # EL VEREDICTO SIGUE SIENDO CONTRA EL ESCALÓN; EL OTRO ES INFORMATIVO (NO SE ORDENAN: UNO NO ES SIEMPRE MENOR QUE EL OTRO)
    assert c.cumple == (c.error_max_mm <= c.umbral_mm)
    assert c.error_trayectoria_max_mm != c.error_max_mm
    texto = sin_etiquetas(pagina(ROBOT, "prueba", [c]))
    assert f"Mayor escalón de la orden (lo que se mueve la punta ordenada de una orden a la siguiente) {c.escalon_max_mm:.1f} mm" in texto
    assert f"contra la trayectoria que une las órdenes con rectas (solo informativo) {c.error_trayectoria_max_mm:.1f} mm" in texto


def test_f9c_si_no_se_asento_no_se_llama_final():
    plan = plan_ir_y_volver(ROBOT, HOME, PUNTO)
    bueno = simular(ROBOT, plan, ("holgado",) * 3, "ligero_motor_en_la_base")
    ahogado = simular(ROBOT, plan, ("sin_par",) * 3, "pesado")
    assert bueno.asentado and not ahogado.asentado and "sigue en su tope" in ahogado.motivo_no_asentado
    texto_ahogado = sin_etiquetas(pagina(ROBOT, "prueba", [ahogado]))
    assert "no se asentó en 3 s" in texto_ahogado and "Error final de la punta" not in texto_ahogado
    assert "Error final de la punta (tras 3 s de espera)" in sin_etiquetas(pagina(ROBOT, "prueba", [bueno]))
    # EL RESUMEN DE ARRIBA TAMBIÉN LO DICE EN SU RENGLÓN, Y NO LO DICE DEL QUE SÍ SE ASENTÓ (una mutación que quitaba la
    # marca del resumen no tumbaba ninguna prueba: 30-nov)
    assert "(no se asentó)" in texto_ahogado and "(no se asentó)" not in sin_etiquetas(pagina(ROBOT, "prueba", [bueno]))
    # UN BRAZO QUE SIGUE MOVIÉNDOSE (UN MOTOR MUY LENTO) TAMPOCO SE ASENTÓ
    datos = datos_del_robot()
    datos["motores"]["lentisimo"] = dict(datos["motores"]["lento"], velocidad_max_grados_s={"valor": 1.0, "origen": "supuesto"})
    robot = robot_de(datos)
    moviendose = simular(robot, plan_corto(robot, (90.0, 100.0, 100.0)), ("lentisimo",) * 3, "ligero_motor_en_la_base")
    assert not moviendose.asentado and "sigue moviéndose" in moviendose.motivo_no_asentado


def test_f9d_cuenta_de_datos_por_origen_y_grupos():
    c = simular(ROBOT, plan_ir_y_volver(ROBOT, HOME, PUNTO_CERCANO), ("holgado",) * 3, "pesado")
    assert c.total_de_datos == 10 and c.cuentas_de_origen == (("supuesto", 10, (("masas", 4), ("motor holgado", 3), ("lazo", 3))),)
    texto = sin_etiquetas(pagina(ROBOT, "prueba", [c]))
    assert "supuesto: 10 de 10 datos (masas 4, motor holgado 3, lazo 3)" in texto
    # CON UN MOTOR REAL (par y velocidad de fuente, retraso supuesto) LA CUENTA SE PARTE
    real = simular(ROBOT, plan_ir_y_volver(ROBOT, HOME, PUNTO_CERCANO), ("ak80_64",) * 3, "pesado")
    assert [(o, n) for o, n, _ in real.cuentas_de_origen] == [("supuesto", 8), ("fuente", 2)]


def test_f9e_si_la_traza_tiro_filas_la_pagina_lo_dice():
    plan = plan_ir_y_volver(ROBOT, HOME, PUNTO_CERCANO)
    completa = simular(ROBOT, plan, ("holgado",) * 3, "pesado")
    corta = simular(ROBOT, plan, ("holgado",) * 3, "pesado", traza_maxima=50)
    assert completa.filas_tiradas == 0 and corta.filas_tiradas > 0
    assert "La traza tiró" not in sin_etiquetas(pagina(ROBOT, "prueba", [completa]))
    assert f"La traza tiró {corta.filas_tiradas} filas por su tope" in sin_etiquetas(pagina(ROBOT, "prueba", [corta]))
