"""Simulador del motor, bloque 1: los DATOS del archivo del robot (SM8a, SM9a, SM9b, SM9c).

«El programa no abre» es `cargar_robot` levantando ErrorConfiguracion, que es lo que la app muestra y con lo que sale (app.main).
"""
import copy
import dataclasses

import pytest
import yaml

from cosechador.hardware.enlace import abrir_enlace
from cosechador.hardware.motor import ESP32ConMotor, placa_con_motor
from cosechador.robot import ErrorConfiguracion, cargar_robot
from cosechador.simular import simular
from cosechador.movimiento.trayectorias import Paso, tramo_articular
from helpers_simulador import datos_del_robot, datos_del_robot_4gdl, robot_de


def _alterar(ruta, valor=None, borrar=False):
    """El archivo del robot con un dato cambiado o quitado: 'masas.pesado.kg_por_metro.origen'."""
    datos = datos_del_robot()
    nodo = datos
    *camino, ultimo = ruta.split(".")
    for k in camino:
        nodo = nodo[k]
    if borrar:
        del nodo[ultimo]
    else:
        nodo[ultimo] = valor
    return datos


def _abrir_archivo(datos, tmp_path):
    """Lo que hace el programa al abrir: escribe el YAML y lo carga con cargar_robot (el mismo camino que app.main)."""
    ruta = tmp_path / "robot.yaml"
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cargar_robot(str(ruta))


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM8a %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

CASOS_SIN_ORIGEN = [
    # (qué se le hace al archivo, lo que el mensaje debe nombrar: el dato que falta)
    (dict(ruta="masas.pesado.kg_por_metro.origen", borrar=True), ["masas.pesado.kg_por_metro", "origen"]),
    (dict(ruta="masas.ligero_motor_en_el_codo.fruto_kg", valor=0.2), ["fruto_kg", "masas.ligero_motor_en_el_codo", "origen"]),
    (dict(ruta="motores.ak80_64.par_max_nm.origen", borrar=True), ["motores.ak80_64.par_max_nm", "origen"]),
    (dict(ruta="motores.sg90.retraso_s", valor=0.02), ["retraso_s", "motores.sg90", "origen"]),
    (dict(ruta="motores.holgado.velocidad_max_grados_s.origen", valor="adivinado"), ["velocidad_max_grados_s", "origen", "supuesto"]),
]


@pytest.mark.parametrize("que, debe_nombrar", CASOS_SIN_ORIGEN)
def test_sm08a_dato_sin_origen_no_abre(que, debe_nombrar, tmp_path):
    with pytest.raises(ErrorConfiguracion) as error:
        _abrir_archivo(_alterar(**que), tmp_path)
    for texto in debe_nombrar:
        assert texto in str(error.value), f"el mensaje no dice {texto!r}: {error.value}"
    # CONTROL: EL ARCHIVO SIN ALTERAR SÍ ABRE
    assert _abrir_archivo(datos_del_robot(), tmp_path).masas


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM9a %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

CASOS_IMPOSIBLES = [
    ("motores.holgado.par_max_nm.valor", 0, ["motores.holgado", "par_max_nm", "mayor que 0"]),
    ("motores.holgado.par_max_nm.valor", -5, ["motores.holgado", "par_max_nm", "mayor que 0"]),
    ("motores.lento.velocidad_max_grados_s.valor", 0, ["motores.lento", "velocidad_max_grados_s", "mayor que 0"]),
    ("motores.sg90.retraso_s.valor", -0.01, ["motores.sg90", "retraso_s", "al menos 0"]),
    ("motores.sg90.par_max_nm.valor", float("nan"), ["motores.sg90.par_max_nm", "finito"]),
    ("masas.pesado.kg_por_metro.valor", 0, ["masas.pesado", "kg_por_metro", "mayor que 0"]),
    ("masas.pesado.fruto_kg.valor", -0.1, ["masas.pesado", "fruto_kg", "al menos 0"]),
]


@pytest.mark.parametrize("ruta, valor, debe_decir", CASOS_IMPOSIBLES)
def test_sm09a_motor_imposible_se_rechaza(ruta, valor, debe_decir, tmp_path):
    with pytest.raises(ErrorConfiguracion) as error:
        robot_de(_alterar(ruta, valor))
    for texto in debe_decir:
        assert texto in str(error.value), f"el mensaje no dice {texto!r}: {error.value}"
    # EL RETRASO DE CERO SÍ ES POSIBLE (UN MOTOR SIN RETRASO DECLARADO): NO SE RECHAZA
    assert robot_de(_alterar("motores.sg90.retraso_s.valor", 0)).motores["sg90"].retraso_s.valor == 0


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM9b %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm09b_robot_que_el_modelo_no_cubre():
    # (1) UN BRAZO DE 4 ARTICULACIONES (EL ROBOT DE PRUEBA DEL REPOSITORIO), CON MOTORES ELEGIDOS
    cuatro = datos_del_robot_4gdl()
    base = datos_del_robot()
    cuatro.update(masas=base["masas"], motores=base["motores"],
                  simulacion={"motores": ["holgado"] * 4, "postura_inicial": [90, 90, 90, 90]})
    with pytest.raises(ErrorConfiguracion, match=r"no cubre este robot.*3 articulaciones"):
        robot_de(cuatro)
    # (2) DE 3 ARTICULACIONES PERO DE OTRA FORMA (LA BASE CON DESPLAZAMIENTO a, SIN SOLVER QUE LO REVISE)
    raro = datos_del_robot()
    raro["simulacion"]["motores"] = ["holgado"] * 3
    raro["articulaciones"][0]["dh"]["a"] = 50
    del raro["cinematica_inversa"]
    del raro["puntos_demo_mm"]
    raro["home_mm"] = [50, 0, 1065]
    with pytest.raises(ErrorConfiguracion, match="no cubre este robot"):
        robot_de(raro)
    # CONTROL: EL MISMO ROBOT DE 4 ARTICULACIONES, SIN ELEGIR MOTORES, ABRE COMO SIEMPRE
    cuatro["simulacion"] = {"postura_inicial": "home"}
    assert robot_de(cuatro).gdl == 4
    # (3) UN NOMBRE DE MOTOR QUE NO EXISTE O UNA LISTA DE LARGO EQUIVOCADO TAMPOCO ABREN
    with pytest.raises(ErrorConfiguracion, match="¿Será 'holgado'"):
        robot_de(_alterar("simulacion.motores", ["holgad0"] * 3))
    with pytest.raises(ErrorConfiguracion, match="un nombre de motor por articulación"):
        robot_de(_alterar("simulacion.motores", ["holgado"] * 2))


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM9c %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _corrida_con(datos, tmp_path):
    """La misma orden, con lo que diga el archivo: SOLO CAMBIA EL ARCHIVO, no hay un `if` por motor en ningún lado."""
    robot = _abrir_archivo(datos, tmp_path)
    inicio, fin = robot.postura_home, (90.0, 150.0, 180.0)
    plan = [Paso(servos=p.servos) for p in tramo_articular(robot, inicio, fin)]
    return robot, simular(robot, plan, ("holgado",) * 3, "ligero_motor_en_la_base")


def test_sm09c_otro_motor_es_solo_un_dato(tmp_path, monkeypatch):
    # 1) CAMBIAR UN DATO DEL MOTOR: EL «holgado» CON 5 N·m DEJA DE SOSTENER EL BRAZO ESTIRADO
    _, con_par = _corrida_con(datos_del_robot(), tmp_path)
    robot_flaco, sin_par = _corrida_con(_alterar("motores.holgado.par_max_nm.valor", 5), tmp_path)
    assert robot_flaco.motores["holgado"].par_max_nm.valor == 5
    assert con_par.error_final_mm < 10 and not any(par for par, _ in con_par.topo)
    assert sin_par.error_final_mm > 100 and sin_par.topo[1][0], "con 5 N·m el hombro debía topar y quedarse corto"
    # 2) ELEGIR OTRO MOTOR: UN NOMBRE EN `simulacion.motores`, Y LA PLACA QUE ABRE EL PROGRAMA LO USA
    monkeypatch.delenv("ROBOT_PUERTO", raising=False)
    for nombre in ("sg90", "ak80_64"):
        robot = _abrir_archivo(_alterar("simulacion.motores", [nombre] * 3), tmp_path)
        placa = abrir_enlace(robot=robot).dispositivo
        assert isinstance(placa, ESP32ConMotor)
        assert placa.lazo.par_max == (robot.motores[nombre].par_max_nm.valor,) * 3
    # 3) UN MOTOR NUEVO ES UNA ENTRADA NUEVA DEL ARCHIVO
    datos = datos_del_robot()
    datos["motores"]["mi_motor"] = copy.deepcopy(datos["motores"]["holgado"])
    datos["motores"]["mi_motor"]["par_max_nm"]["valor"] = 77
    datos["simulacion"]["motores"] = ["mi_motor"] * 3
    assert placa_con_motor(_abrir_archivo(datos, tmp_path)).lazo.par_max == (77.0, 77.0, 77.0)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F2: LO QUE HARÍA TRONAR A LA PLACA NO ABRE %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _con_motores_elegidos(ruta=None, valor=None, borrar=()):
    datos = datos_del_robot()
    datos["simulacion"]["motores"] = ["holgado"] * 3
    if ruta:
        nodo = datos
        *camino, ultimo = ruta.split(".")
        for k in camino:
            nodo = nodo[k]
        nodo[ultimo] = valor
    for llave in borrar:
        del datos[llave]
    return datos


CASOS_QUE_TRONARIAN = [
    # (qué se altera, lo que el mensaje debe nombrar)
    (dict(ruta="simulacion.paso_ms", valor=50), ["paso_ms", "demasiado grueso"]),
    (dict(ruta="motores.holgado.par_max_nm.valor", valor=1e300), ["par_max_nm", "motores.holgado", "no puede pasar de"]),
    (dict(ruta="simulacion.frecuencia_lazo_hz.valor", valor=500), ["paso_ms", "frecuencia", "demasiado grueso"]),
    (dict(ruta="simulacion.frecuencia_lazo_hz.valor", valor=float("inf")), ["frecuencia_lazo_hz", "finito"]),
    (dict(ruta="simulacion.frecuencia_lazo_hz.valor", valor=float("nan")), ["frecuencia_lazo_hz", "finito"]),
    (dict(ruta="simulacion.frecuencia_lazo_hz.valor", valor=1e300), ["paso_ms", "demasiado grueso"]),
    (dict(ruta="simulacion.tiempo_integral_s.valor", valor=0.001), ["tiempo_integral_s", "inestable", "al menos"]),
    (dict(ruta="simulacion.escenario", valor=["pesado"]), ["simulacion.escenario", "no está en 'masas'"]),
    (dict(ruta="simulacion.escenario", valor={"a": 1}), ["simulacion.escenario"]),
    (dict(ruta="simulacion.puesta_al_dia_s", valor=0), ["puesta_al_dia_s", "mayor que 0"]),
    (dict(borrar=("cinematica_inversa",)), ["postura_inicial", "home", "HOME"]),
]


@pytest.mark.parametrize("que, debe_nombrar", CASOS_QUE_TRONARIAN)
def test_f2_lo_que_haria_tronar_a_la_placa_se_rechaza_al_cargar(que, debe_nombrar, tmp_path):
    with pytest.raises(ErrorConfiguracion) as error:
        robot_de(_con_motores_elegidos(**que))          # ErrorConfiguracion, no un error crudo: es lo único que app.main atrapa
    for texto in debe_nombrar:
        assert texto in str(error.value), f"el mensaje no dice {texto!r}: {error.value}"
    # CONTROL: EL MISMO ARCHIVO SIN ALTERAR, CON MOTORES ELEGIDOS, ABRE Y LA PLACA SE ARMA
    assert placa_con_motor(robot_de(_con_motores_elegidos())).lazo.par_max == (1000.0,) * 3


def test_f2_la_misma_comprobacion_la_hace_la_placa():
    """Un hecho, un lugar: la placa rechaza lo mismo que el archivo (con SimulacionInestable) usando la misma función."""
    robot = robot_de(_con_motores_elegidos())
    from cosechador.robot.dinamica import SimulacionInestable
    with pytest.raises(SimulacionInestable, match="demasiado grueso"):
        placa_con_motor(robot, paso_s=0.05)
    robot_integral = robot_de(_alterar("simulacion.tiempo_integral_s.valor", 0.25))
    with pytest.raises(SimulacionInestable, match="inestable"):
        placa_con_motor(dataclasses.replace(robot_integral, simulacion=dataclasses.replace(
            robot_integral.simulacion, tiempo_integral_s=dataclasses.replace(robot_integral.simulacion.tiempo_integral_s, valor=0.001))),
            motores=("holgado",) * 3)
    # SIN MOTORES ELEGIDOS NO SE COMPRUEBA NADA (EL ARCHIVO ENTREGADO NO ELIGE): ABRE COMO SIEMPRE AUNQUE EL LAZO SEA MALO
    assert robot_de(_alterar("simulacion.tiempo_integral_s.valor", 0.001)).simulacion.motores is None
