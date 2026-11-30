"""Simulador del motor, bloque 1: el MODELO del brazo (SM6a a SM6e). El nombre de cada prueba lleva el número del criterio.

Cada comprobación es una función que DEVUELVE LA CIFRA MEDIDA: la prueba de su criterio la compara con el margen, y
SM6e la corre otra vez con el modelo alterado desde aquí (gravedad ×0.9, Coriolis ×0.9, paso de cálculo muy grueso) y
exige que cada una de las comprobaciones se ponga roja. El producto no trae interruptores de sabotaje.
"""
import math

import numpy as np
import pytest

from cosechador.robot import cargar_robot
from cosechador.robot.cinematica import cinematica_directa, matrices
from cosechador.robot.dinamica import GRAVEDAD, ModeloBrazo, SimuladorBrazo
from helpers_simulador import ESCENARIOS, modelo_de

ROBOT = cargar_robot()

# CIFRAS DE LA CUENTA DE PARES YA COMPROBADA (datos/scripts/pares, hecha con SymPy fuera del producto):
# [sostén del hombro, sostén del codo (N·m), inercia vista por el hombro, vista por el codo (kg·m2)], brazo recto y horizontal
ANCLAS = {
    "ligero_motor_en_la_base": (10.41, 3.45, 1.618, 0.255),
    "ligero_motor_en_el_codo": (16.30, 3.45, 2.218, 0.255),
    "pesado": (31.69, 6.57, 4.233, 0.466),
}
MARGEN_SOSTEN = 0.01        # SM6a: 1 %
MARGEN_ENERGIA = 1e-6       # SM6b: deriva relativa de la energía (la cuenta de SymPy exigía lo mismo)
MARGEN_PERIODO = 0.02       # SM6c: 2 %
MARGEN_CINEMATICA = 1e-3    # SM6c: la segunda cuenta, desde la cinemática del proyecto
MARGEN_PASO = 0.01          # SM6d: 1 %
PASO_GRUESO = 0.05          # s: «muy grueso» para SM6e (a 0.1 s el integrador ya no da números finitos)


def _masas(escenario):
    e = ROBOT.masas[escenario]
    return (e.kg_por_metro.valor, e.motor_codo_kg.valor, e.herramienta_kg.valor, e.fruto_kg.valor)


def _trozos(escenario, q2, q3, n=1000):
    """El brazo en el plano vertical, a mano: [(masa, distancia horizontal al eje del hombro, altura sobre el hombro, eslabón)].
    Cada barra son `n` trozos; el motor, la herramienta y el fruto son masas puntuales. Sin ninguna fórmula del modelo."""
    lam, m_motor, m_herr, m_fruto = _masas(escenario)
    a2, a3, largo = (ROBOT.articulaciones[1].a / 1000, ROBOT.articulaciones[2].a / 1000, ROBOT.efector.largo / 1000)
    c2, s2, c23, s23 = math.cos(q2), math.sin(q2), math.cos(q2 + q3), math.sin(q2 + q3)
    codo = (a2 * c2, a2 * s2)
    trozos = []
    for k in range(n):
        r = (k + 0.5) / n * a2
        trozos.append((lam * a2 / n, r * c2, r * s2, 2))
    for k in range(n):
        r = (k + 0.5) / n * a3
        trozos.append((lam * a3 / n, codo[0] + r * c23, codo[1] + r * s23, 3))
    trozos.append((m_motor, codo[0], codo[1], 2))
    for masa, r in ((m_herr, a3 + largo / 2), (m_fruto, a3 + largo)):
        trozos.append((masa, codo[0] + r * c23, codo[1] + r * s23, 3))
    return trozos, codo


def sosten_a_mano(escenario, q2, q3):
    """(par en el hombro, par en el codo) para sostener quieta la postura: g · Σ masa · distancia horizontal al eje."""
    trozos, codo = _trozos(escenario, q2, q3)
    hombro = GRAVEDAD * sum(m * x for m, x, _, _ in trozos)
    codo_par = GRAVEDAD * sum(m * (x - codo[0]) for m, x, _, eslabon in trozos if eslabon == 3)
    return hombro, codo_par


def par_de_sosten(modelo, q2, q3):
    """El par que el MODELO pide para dejar quieta la postura: el que anula la aceleración (τ = −M·a con τ = 0)."""
    a1, a2, a3 = modelo.aceleraciones(q2, q3, 0, 0, 0, 0, 0, 0)
    m11, m22, m23, m33 = modelo.inercia(q2, q3)
    return -(m22 * a2 + m23 * a3), -(m23 * a2 + m33 * a3)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% LAS COMPROBACIONES: CADA UNA DEVUELVE SU CIFRA %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def comprobar_sosten(modelo, escenario):
    """SM6a: (peor diferencia relativa contra la suma a mano, peor diferencia relativa contra las cifras ancla)."""
    contra_mano = 0.0
    for q2, q3 in ((0.0, 0.0), (0.7, -0.4), (1.9, -2.1), (-0.3, -1.0), (1.2, -0.2)):
        mano = sosten_a_mano(escenario, q2, q3)
        modelo_ = par_de_sosten(modelo, q2, q3)
        contra_mano = max(contra_mano, max(abs(a - b) / abs(b) for a, b in zip(modelo_, mano) if abs(b) > 1e-6))
    hombro, codo = par_de_sosten(modelo, 0.0, 0.0)
    m11, m22, _, m33 = modelo.inercia(0.0, 0.0)
    contra_ancla = max(abs(x - y) / y for x, y in zip((hombro, codo, m22, m33), ANCLAS[escenario]))
    return contra_mano, contra_ancla


CONDICION_INICIAL = ((0.3, 0.5, -0.8), (1.0, -0.7, 1.2))      # LA MISMA QUE USABA LA CUENTA DE SYMPY


def comprobar_energia(modelo, paso=0.001, duracion=2.0):
    """SM6b: deriva relativa de la energía al soltar el brazo, sin motor, sin fricción y sin topes."""
    q0, v0 = CONDICION_INICIAL
    sim = SimuladorBrazo(modelo, q0, v0, topes=False, paso=paso)
    e0 = sim.energia()
    energias = [e0]
    for _ in range(int(round(duracion / paso))):
        sim.paso_rk4()
        energias.append(sim.energia())
    m11, m22, m23, m33 = modelo.inercia(q0[1], q0[2])
    cinetica = 0.5 * (m11 * v0[0] ** 2 + m22 * v0[1] ** 2 + 2 * m23 * v0[1] * v0[2] + m33 * v0[2] ** 2)
    return (max(energias) - min(energias)) / cinetica


def comprobar_pendulo(modelo, escenario):
    """SM6c: diferencia relativa entre el periodo simulado y el de la cuenta a mano, con la base y el codo fijos."""
    trozos, _ = _trozos(escenario, -math.pi / 2, 0.0)             # BRAZO RECTO COLGANDO HACIA ABAJO
    r = [abs(y) for _, _, y, _ in trozos]                          # distancia al hombro = |altura| con el brazo colgando
    inercia = sum(m * d * d for (m, _, _, _), d in zip(trozos, r))
    momento = sum(m * d for (m, _, _, _), d in zip(trozos, r))
    periodo_a_mano = 2 * math.pi * math.sqrt(inercia / (GRAVEDAD * momento))
    sim = SimuladorBrazo(modelo, (0.0, -math.pi / 2 + 0.05, 0.0), fijas=(True, False, True), topes=False, paso=0.001)
    cruces, anterior, t_anterior = [], sim.q[1] + math.pi / 2, 0.0
    while len(cruces) < 7 and sim.t < 10 * periodo_a_mano:
        sim.paso_rk4()
        ahora = sim.q[1] + math.pi / 2
        if anterior * ahora < 0:       # CRUCE POR ABAJO: INTERPOLACIÓN LINEAL ENTRE LOS DOS PASOS
            cruces.append(t_anterior + (sim.t - t_anterior) * anterior / (anterior - ahora))
        anterior, t_anterior = ahora, sim.t
    assert len(cruces) == 7, "control: el péndulo no cruzó siete veces por abajo"
    periodo = 2 * (cruces[-1] - cruces[0]) / (len(cruces) - 1)    # CADA CRUCE ES MEDIO PERIODO
    return abs(periodo - periodo_a_mano) / periodo_a_mano


def comprobar_contra_cinematica(modelo, rng_semilla=20261130):
    """SM6c, segunda cuenta: M y g hechas numéricamente desde la cinemática directa del proyecto (diferencias finitas
    sobre trozos con masa), contra la forma cerrada. Devuelve la peor diferencia relativa."""
    lam, m_motor, m_herr, m_fruto = (modelo.masas.kg_por_metro, modelo.masas.motor_codo_kg, modelo.masas.herramienta_kg,
                                     modelo.masas.fruto_kg)
    largo = ROBOT.efector.largo
    n = 200
    s = (np.arange(n) + 0.5) / n

    def puntos(q_grados):
        T = matrices(ROBOT, q_grados)
        o = [t[:3, 3] / 1000 for t in T]
        masas, pos = [], []
        for i in (1, 2):
            tramo = o[i + 1] - o[i]
            masas += [lam * np.linalg.norm(tramo) / n] * n
            pos += [o[i] + sk * tramo for sk in s]
        masas += [m_motor, m_herr, m_fruto]
        pos += [o[2], (T[-1] @ (largo / 2, 0, 0, 1))[:3] / 1000, (T[-1] @ (largo, 0, 0, 1))[:3] / 1000]
        return np.array(masas), np.array(pos)

    rng = np.random.default_rng(rng_semilla)
    h = 1e-3    # GRADOS
    peor = 0.0
    for _ in range(5):
        q = np.degrees([rng.uniform(-3, 3), rng.uniform(-1.5, 1.5), rng.uniform(-2.5, 2.5)])
        m, _ = puntos(q)
        jac = np.zeros((len(m), 3, 3))
        grav = np.zeros(3)
        for i in range(3):
            dq = np.zeros(3)
            dq[i] = h
            mas, mas_pos = puntos(q + dq)
            menos, menos_pos = puntos(q - dq)
            jac[:, :, i] = (mas_pos - menos_pos) / (2 * math.radians(h))
            grav[i] = GRAVEDAD * (mas @ mas_pos[:, 2] - menos @ menos_pos[:, 2]) / (2 * math.radians(h))
        M_num = np.einsum("k,kai,kaj->ij", m, jac, jac)
        q_rad = np.radians(q)
        m11, m22, m23, m33 = modelo.inercia(q_rad[1], q_rad[2])
        M_cerrada = np.array([[m11, 0, 0], [0, m22, m23], [0, m23, m33]])
        g_cerrada = np.array(modelo.gravedad(q_rad[1], q_rad[2]))
        peor = max(peor, np.abs(M_num - M_cerrada).max() / np.abs(M_num).max(),
                   np.abs(grav - g_cerrada).max() / np.abs(grav).max())
    return peor


def comprobar_paso(modelo, paso=0.001, duracion=1.5):
    """SM6d: cambio relativo del resultado al reducir el paso de cálculo a la mitad."""
    q0, v0 = CONDICION_INICIAL
    finales = []
    for h in (paso, paso / 2):
        sim = SimuladorBrazo(modelo, q0, v0, topes=False, paso=h)
        sim.avanzar(duracion)
        finales.append(np.array(sim.q + sim.v))
    recorrido = np.abs(finales[1][:3] - np.array(q0)).max()
    return float(np.abs(finales[0] - finales[1]).max() / recorrido)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% LAS PRUEBAS DE CADA CRITERIO %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

@pytest.mark.parametrize("escenario", ESCENARIOS)
def test_sm06a_el_par_de_sosten_coincide(escenario):
    contra_mano, contra_ancla = comprobar_sosten(modelo_de(ROBOT, escenario), escenario)
    assert contra_mano < MARGEN_SOSTEN, f"contra la suma a mano: {contra_mano:.2e}"
    assert contra_ancla < MARGEN_SOSTEN, f"contra las cifras de la cuenta de pares: {contra_ancla:.2e}"


def test_sm06b_el_brazo_suelto_conserva_la_energia():
    for escenario in ESCENARIOS:
        deriva = comprobar_energia(modelo_de(ROBOT, escenario))
        assert deriva < MARGEN_ENERGIA, f"{escenario}: deriva relativa {deriva:.2e}"


@pytest.mark.parametrize("escenario", ESCENARIOS)
def test_sm06c_cae_hacia_abajo_y_oscila_como_pendulo(escenario):
    modelo = modelo_de(ROBOT, escenario)
    # CAE: SUELTO DESDE LA HORIZONTAL, LA PUNTA PIERDE ALTURA (LA ALTURA SALE DE LA CINEMÁTICA DEL PROYECTO)
    sim = SimuladorBrazo(modelo, (0.0, 0.0, 0.0), fijas=(True, False, True), topes=False)
    z0 = cinematica_directa(ROBOT, np.degrees(sim.q))[2]
    sim.avanzar(0.4)
    z1 = cinematica_directa(ROBOT, np.degrees(sim.q))[2]
    assert sim.q[1] < -0.1 and z1 < z0 - 50, f"la punta debía bajar: z {z0:.0f} -> {z1:.0f} mm"
    # OSCILA CON EL PERIODO DE LA CUENTA A MANO
    error = comprobar_pendulo(modelo, escenario)
    assert error < MARGEN_PERIODO, f"periodo: {error:.2%} de diferencia"
    # SEGUNDA CUENTA, DESDE LA CINEMÁTICA DIRECTA DEL PROYECTO
    assert comprobar_contra_cinematica(modelo) < MARGEN_CINEMATICA


def test_sm06d_el_paso_de_calculo_no_cambia_el_resultado():
    for escenario in ESCENARIOS:
        cambio = comprobar_paso(modelo_de(ROBOT, escenario))
        assert cambio < MARGEN_PASO, f"{escenario}: cambió {cambio:.2e}"


class _CoriolisAlterado(ModeloBrazo):
    """El mismo modelo con los términos de velocidad al 90 %: se les suma el 10 % que falta al par."""

    def aceleraciones(self, q2, q3, v1, v2, v3, t1, t2, t3, bloq1=False, bloq2=False, bloq3=False):
        c1, c2, c3 = self.coriolis(q2, q3, v1, v2, v3)
        return super().aceleraciones(q2, q3, v1, v2, v3, t1 + 0.1 * c1, t2 + 0.1 * c2, t3 + 0.1 * c3,
                                     bloq1, bloq2, bloq3)


def _todas_las_comprobaciones(modelo, escenario, paso=0.001):
    """Las cuatro comprobaciones del modelo -> {criterio: ¿pasa?}, con SU cifra y SU margen (los mismos de arriba)."""
    contra_mano, contra_ancla = comprobar_sosten(modelo, escenario)
    return {
        "SM6a": max(contra_mano, contra_ancla) < MARGEN_SOSTEN,
        "SM6b": comprobar_energia(modelo) < MARGEN_ENERGIA,
        "SM6c": comprobar_pendulo(modelo, escenario) < MARGEN_PERIODO and comprobar_contra_cinematica(modelo) < MARGEN_CINEMATICA,
        "SM6d": comprobar_paso(modelo, paso=paso) < MARGEN_PASO,
    }


def test_sm06e_el_sabotaje_tumba_las_comprobaciones():
    escenario = "ligero_motor_en_el_codo"
    masas = modelo_de(ROBOT, escenario).masas
    # CONTROL: SIN ALTERAR, LAS CUATRO PASAN (SI NO, TUMBARLAS NO DEMUESTRA NADA)
    assert _todas_las_comprobaciones(modelo_de(ROBOT, escenario), escenario) == dict.fromkeys(("SM6a", "SM6b", "SM6c", "SM6d"), True)
    sabotajes = {
        "gravedad x0.9": _todas_las_comprobaciones(ModeloBrazo(ROBOT, masas, g=0.9 * GRAVEDAD), escenario),
        "Coriolis x0.9": _todas_las_comprobaciones(_CoriolisAlterado(ROBOT, masas), escenario),
        "paso muy grueso": _todas_las_comprobaciones(modelo_de(ROBOT, escenario), escenario, paso=PASO_GRUESO),
    }
    caen = {nombre: sorted(c for c, ok in r.items() if not ok) for nombre, r in sabotajes.items()}
    assert caen["gravedad x0.9"] == ["SM6a", "SM6c"], caen
    assert caen["Coriolis x0.9"] == ["SM6b"], caen
    assert caen["paso muy grueso"] == ["SM6d"], caen
    # CADA UNA DE LAS CUATRO COMPROBACIONES CAYÓ AL MENOS CON UN SABOTAJE
    assert {c for fallan in caen.values() for c in fallan} == {"SM6a", "SM6b", "SM6c", "SM6d"}
