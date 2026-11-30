"""Piezas compartidas por las pruebas del simulador del motor (no son pruebas)."""
import copy
import os

import yaml

from cosechador.hardware.enlace import formatear_comando
from cosechador.hardware.motor import placa_con_motor
from cosechador.movimiento.trayectorias import tramo_articular
from cosechador.robot.config import ROBOT_POR_OMISION, robot_desde_dict
from cosechador.robot.dinamica import ModeloBrazo, Masas

from helpers_guardia import CARPETA_PRUEBAS, Reloj  # noqa: F401  (Reloj se reexporta)

ESCENARIOS = ("ligero_motor_en_la_base", "ligero_motor_en_el_codo", "pesado")


def datos_del_robot():
    """El archivo del robot tal como está entregado, como diccionario que la prueba puede alterar sin tocar el archivo."""
    with open(ROBOT_POR_OMISION, encoding="utf-8") as f:
        return copy.deepcopy(yaml.safe_load(f))


def datos_del_robot_4gdl():
    with open(os.path.join(CARPETA_PRUEBAS, "robots", "brazo_4gdl.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def robot_de(datos):
    return robot_desde_dict(datos)


def modelo_de(robot, escenario, **kw):
    return ModeloBrazo(robot, Masas.desde_escenario(robot.masas[escenario]), **kw)


def placa(robot, motores=("holgado",) * 3, escenario="ligero_motor_en_la_base", reloj=None, **kw):
    """(placa con motor, reloj) con el reloj en 1000 s; la prueba lo mueve."""
    reloj = reloj or Reloj()
    return placa_con_motor(robot, motores=motores, escenario=escenario, reloj=reloj, **kw), reloj


def escribir(p, reloj, servos):
    """Una orden de la placa, como la mandaría el enlace: enteros, una línea."""
    p.write(formatear_comando(*servos))


def llevar(p, reloj, de, a, cada=0.05):
    """Manda las órdenes de un movimiento articular de `de` a `a` (lo que haría el planeador: nunca más de 15° por paso),
    una cada `cada` s, con el reloj moviéndose. Devuelve la hora de la última orden."""
    for paso in tramo_articular(p.robot, de, a):
        reloj.t += cada
        escribir(p, reloj, paso.servos)
    return reloj.t


def ir_a(p, reloj, a, cada=0.05):
    """Lleva la placa a `a` desde donde está su última orden (o desde su postura simulada si aún no ha recibido ninguna)."""
    de = p.ordenes[-1][1] if p.ordenes else p.postura()
    return llevar(p, reloj, de, a, cada)
