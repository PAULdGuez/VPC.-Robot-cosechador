"""Simulador del motor, bloque 1: la PLACA virtual con motor (SM1a, SM2 a SM5, SM7, SM11 a SM15).

El nombre de cada prueba lleva el número de su criterio (ver planes/2026-11-30-criterios-simulador-del-motor-v2.md, sección 8).
El reloj es siempre el de la prueba: nada espera de verdad.
"""
import copy
import dataclasses
import statistics
import time

import numpy as np
import pytest

from cosechador.hardware.enlace import ESP32Virtual, Enlace, abrir_enlace
from cosechador.hardware.guardia import GuardiaDeSalida
from cosechador.hardware.motor import ESP32ConMotor, enlace_con_motor, guardia_con_motor, placa_con_motor
from cosechador.movimiento.trayectorias import Paso, plan_ir_y_volver, tramo_articular
from cosechador.robot import cargar_robot
from cosechador.robot.config import Dato
from cosechador.robot.dinamica import SimuladorBrazo, SimulacionInestable
from cosechador.simular import pagina, simular
from helpers_simulador import Reloj, datos_del_robot, escribir, ir_a, placa, robot_de

ROBOT = cargar_robot()
HOME = ROBOT.postura_home
ESPERA_FINAL = 3.0       # s tras la última orden antes de medir dónde quedó el brazo (asentamiento_s del archivo)


def con_motores(nombres=("holgado",) * 3, nuevos=None, **cambios):
    """Robot del archivo con motores elegidos y, si se pide, datos distintos: {'ruta.separada.por.puntos': valor}.
    `nuevos`: {nombre: (motor del que copiar, {campo: valor nuevo})}, motores que se agregan al catálogo."""
    datos = datos_del_robot()
    for nombre, (de, valores) in (nuevos or {}).items():
        datos["motores"][nombre] = copy.deepcopy(datos["motores"][de])
        for campo, valor in valores.items():
            datos["motores"][nombre][campo]["valor"] = valor
    datos["simulacion"]["motores"] = list(nombres)
    for ruta, valor in cambios.items():
        nodo = datos
        *camino, ultimo = ruta.split(".")
        for k in camino:
            nodo = nodo[k]
        nodo[ultimo] = valor
    return robot_de(datos)


def errores_de_posicion(p, objetivo):
    return np.abs(np.array(p.postura()) - np.array(objetivo))


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM1 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm01a_sin_motor_la_placa_es_la_de_hoy(monkeypatch):
    monkeypatch.delenv("ROBOT_PUERTO", raising=False)
    assert ROBOT.simulacion.motores is None, "el archivo entregado no debe elegir motores"
    enlace = abrir_enlace(robot=ROBOT)
    assert type(enlace.dispositivo) is ESP32Virtual and enlace.nombre == "ESP32 virtual"
    enlace.dispositivo.leer_respuestas()
    assert enlace.enviar(90, 45, 45) == ("90,45,45", [])
    assert enlace.dispositivo.angulos == (90, 45, 45)         # AL INSTANTE: SIN TIEMPO, SIN BRAZO DETRÁS
    # IGUAL QUE HOY CUANDO SE LLAMA SIN ROBOT, Y CUANDO EL ROBOT TRAE LOS DATOS PERO NO ELIGE MOTORES
    assert type(abrir_enlace().dispositivo) is ESP32Virtual
    assert ROBOT.masas and ROBOT.motores           # LOS DATOS ESTÁN; SOLO FALTA ELEGIR

    # CON MOTORES ELEGIDOS Y SIN PUERTO, SÍ HAY MOTOR; CON PUERTO MANDA LA PLACA REAL
    con = con_motores()
    assert isinstance(abrir_enlace(robot=con).dispositivo, ESP32ConMotor)
    monkeypatch.setenv("ROBOT_PUERTO", "/dev/falso")
    monkeypatch.setattr("cosechador.hardware.enlace.ESP32Serial", lambda puerto: type("S", (), {"nombre": "serial falso"})())
    assert abrir_enlace(robot=con).nombre == "serial falso"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM2 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

DESTINO_ALCANZABLE = (60, 120, 100)          # BASE 60°, HOMBRO A 60° DE ELEVACIÓN, CODO PLEGADO 80°


def test_sm02a_motor_holgado_llega():
    p, reloj = placa(ROBOT)
    ir_a(p, reloj, DESTINO_ALCANZABLE)
    reloj.t += ESPERA_FINAL
    assert (errores_de_posicion(p, DESTINO_ALCANZABLE) < 1.0).all(), errores_de_posicion(p, DESTINO_ALCANZABLE)


def test_sm02b_motor_holgado_se_queda():
    p, reloj = placa(ROBOT)
    ir_a(p, reloj, DESTINO_ALCANZABLE)
    reloj.t += ESPERA_FINAL
    llegada = np.array(p.postura())
    peor = 0.0
    for _ in range(50):                            # 5 s, MIRANDO CADA 0.1 s
        reloj.t += 0.1
        peor = max(peor, np.abs(np.array(p.postura()) - llegada).max())
    assert peor < 0.1, f"se movió {peor:.3f}° solo"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM3 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# BRAZO ESTIRADO A 30° SOBRE LA HORIZONTAL: EL HOMBRO PIDE ≈ 9 N·m EN EL ESCENARIO LIGERO; «sin_par» TIENE 5
PEDIDO_SIN_PAR = (90, 150, 180)
MOTORES_SIN_PAR = ("holgado", "sin_par", "holgado")


def test_sm03a_motor_sin_par_no_llega():
    p, reloj = placa(ROBOT, MOTORES_SIN_PAR)
    ir_a(p, reloj, PEDIDO_SIN_PAR)
    reloj.t += ESPERA_FINAL
    quedo = errores_de_posicion(p, PEDIDO_SIN_PAR)
    assert quedo[1] > 5.0, f"el hombro debía quedarse corto y quedó a {quedo[1]:.2f}° de lo ordenado"
    # NO SOLO CORTO: CON 5 N·M NO PUEDE SOSTENER NI A MEDIAS UN BRAZO QUE PIDE 9, ASÍ QUE SE CAE HASTA LA HORIZONTAL (servo 180)
    assert abs(p.postura()[1] - 180.0) < 1.0, f"el hombro debía caer hasta el tope y quedó en {p.postura()[1]:.1f}"
    assert quedo[0] < 1.0 and quedo[2] < 1.0                  # CONTROL: LOS OTROS DOS MOTORES SÍ LLEGAN
    # CONTROL: CON EL MOTOR HOLGADO EN EL HOMBRO LA MISMA ORDEN SÍ SE CUMPLE
    p2, reloj2 = placa(ROBOT)
    ir_a(p2, reloj2, PEDIDO_SIN_PAR)
    reloj2.t += ESPERA_FINAL
    assert (errores_de_posicion(p2, PEDIDO_SIN_PAR) < 1.0).all()


def test_sm03b_el_reporte_dice_quien_topo():
    plan = [Paso(servos=s.servos) for s in tramo_articular(ROBOT, HOME, PEDIDO_SIN_PAR)]
    corrida = simular(ROBOT, plan, MOTORES_SIN_PAR, "ligero_motor_en_la_base")
    assert [par for par, _ in corrida.topo] == [False, True, False], corrida.topo
    assert corrida.error_final_mm > ROBOT.simulacion.umbral_punta_mm
    texto = pagina(ROBOT, "prueba", [corrida])
    assert "hombro: topó en par" in texto and "base: topó" not in texto and "codo: topó" not in texto
    assert f"{corrida.error_final_mm:.1f} mm" in texto           # CUÁNTO SE QUEDÓ ATRÁS LA PUNTA


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM4 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

INICIO_BASE = (0.0, HOME[1], HOME[2])
FIN_BASE = (150.0, HOME[1], HOME[2])       # LA BASE GIRA 150° A 300°/S (15° CADA 50 ms); EL MOTOR «lento» DA 100°/S
MOTORES_LENTOS = ("lento", "holgado", "holgado")


@dataclasses.dataclass
class GiroDeLaBase:
    p: object
    reloj: object
    t0: float               # HORA EN QUE EMPIEZA TODO
    primera: float          # HORA REAL DE LA PRIMERA ORDEN
    ultima: float           # HORA REAL DE LA ÚLTIMA ORDEN
    atraso_max: float       # LO MÁS QUE EL SERVO 1 ESTUVO DETRÁS DE LO ORDENADO (grados), MEDIDO MIENTRAS AVANZABA EL RELOJ


def _girar_la_base():
    """Gira la base de 0° a 150° con órdenes cada 50 ms, y MIDE EL ATRASO DURANTE EL MOVIMIENTO: cada milisegundo mueve el reloj
    y lee la postura entonces (la simulación no retrocede: preguntar por una hora que ya pasó devuelve la de ahora)."""
    p, reloj = placa(ROBOT, MOTORES_LENTOS, postura_inicial=INICIO_BASE)
    t0 = reloj.t
    pendientes = [paso.servos for paso in tramo_articular(ROBOT, INICIO_BASE, FIN_BASE)]
    horas, atraso = [], 0.0
    for tick in range(1, 501):
        reloj.t = t0 + tick * 0.001
        if tick % 50 == 0 and pendientes:           # LAS ÓRDENES: A LOS 50, 100, ... 500 ms
            escribir(p, reloj, pendientes.pop(0))
            horas.append(reloj.t)
        ordenado = p.ordenes[-1][1][0] if p.ordenes else INICIO_BASE[0]
        atraso = max(atraso, ordenado - p.postura()[0])
    assert not pendientes
    return GiroDeLaBase(p, reloj, t0, horas[0], horas[-1], atraso)


def test_sm04a_motor_lento_se_atrasa_y_alcanza():
    giro = _girar_la_base()
    assert giro.atraso_max > 30.0, f"un motor de 100°/s ordenado a 300°/s debía atrasarse mucho; se atrasó {giro.atraso_max:.1f}°"
    giro.reloj.t += 6.0
    assert abs(giro.p.postura()[0] - FIN_BASE[0]) < 1.0               # Y AL FINAL LLEGA


def test_sm04b_el_atraso_coincide_con_la_cuenta():
    giro = _girar_la_base()
    recorrido = FIN_BASE[0] - INICIO_BASE[0]
    velocidad = ROBOT.motores["lento"].velocidad_max_grados_s.valor
    retraso = ROBOT.motores["lento"].retraso_s.valor
    # A MANO: A LA HORA DE LA ÚLTIMA ORDEN YA SE ORDENÓ TODO EL RECORRIDO, Y EL MOTOR EMPEZÓ A MOVERSE AL RECIBIR LA PRIMERA
    # (MÁS SU RETRASO) Y VA A SU VELOCIDAD TOPE: EL ATRASO ES LA DIFERENCIA
    a_mano = recorrido - velocidad * (giro.ultima - giro.primera - retraso)
    diferencia = abs(giro.atraso_max - a_mano) / a_mano
    mensaje = f"simulado {giro.atraso_max:.2f}° contra la cuenta a mano {a_mano:.2f}° ({diferencia:.3%} de diferencia)"
    assert diferencia <= 0.05, mensaje                    # EL MARGEN DEL CRITERIO
    assert diferencia < 0.01, mensaje                     # Y SE ESPERA MUCHO MENOS: SI SE ABRE, ALGO DEL MODELO SE MOVIÓ


def test_sm04a_un_motor_lento_topa_en_velocidad_y_no_en_par():
    """A su velocidad tope el lazo pide todo el par, pero lo que frena al motor es la velocidad. El reporte no puede
    decir «topó en par» de un motor con par de sobra (lo decía: se vio al leer la primera página, 30-nov)."""
    giro = _girar_la_base()
    giro.reloj.t += 4.0
    giro.p.postura()
    en_par, en_velocidad = giro.p.topo()[0]
    assert en_velocidad and not en_par, (giro.p.tiempo_tope_par, giro.p.tiempo_tope_vel)


def test_sm04c_sigue_y_sostiene_la_ultima_orden():
    giro = _girar_la_base()                                       # AQUÍ DEJAN DE LLEGAR ÓRDENES
    p, reloj, ultima = giro.p, giro.reloj, giro.reloj.t
    en_la_ultima = p.postura()[0]
    reloj.t = ultima + 0.3
    sigue = p.postura()[0]
    assert sigue > en_la_ultima + 15 and sigue < FIN_BASE[0] - 15, (en_la_ultima, sigue)   # SIGUE AVANZANDO, AÚN NO LLEGA
    reloj.t = ultima + 4.0
    assert abs(p.postura()[0] - FIN_BASE[0]) < 1.0               # LLEGA A LA ÚLTIMA ORDEN
    llegada = p.postura()[0]
    for _ in range(30):                                           # Y LA SOSTIENE
        reloj.t += 0.2
        assert abs(p.postura()[0] - llegada) < 0.1


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM5 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _primer_movimiento(robot, destino, hasta=1.0, cada=0.001):
    """Segundos entre la orden y el primer instante en que el brazo simulado se mueve de verdad (None si no se movió)."""
    reloj = Reloj()
    p = placa_con_motor(robot, reloj=reloj)
    inicio = p.postura()
    t0 = reloj.t
    escribir(p, reloj, destino)
    for k in range(1, int(hasta / cada) + 1):
        if max(abs(a - b) for a, b in zip(p.postura(t0 + k * cada), inicio)) > 1e-9:
            return k * cada
    return None


def test_sm05_el_retraso_se_respeta():
    destino = (80, 60, 120)
    for retraso in (0.2, 0.05):
        robot = con_motores(**{"motores.holgado.retraso_s.valor": retraso})
        primero = _primer_movimiento(robot, destino)
        assert primero is not None and primero >= retraso - 1e-9, f"retraso {retraso}: se movió a los {primero} s"
        assert primero < retraso + 0.01, f"retraso {retraso}: tardó de más ({primero} s); el lazo no debía añadir tanto"
    # CONTROL: SIN RETRASO, SE MUEVE ENSEGUIDA (SI NO, LA PRUEBA DE ARRIBA NO DISTINGUIRÍA NADA)
    inmediato = _primer_movimiento(con_motores(**{"motores.holgado.retraso_s.valor": 0.0}), destino)
    assert inmediato is not None and inmediato <= 0.003


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM7 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _correr_demo():
    plan = plan_ir_y_volver(ROBOT, HOME, (500, 300, 1200))
    return simular(ROBOT, plan, ("ak80_64",) * 3, "pesado")


def test_sm07_misma_corrida_mismo_resultado(monkeypatch):
    primera = _correr_demo()
    # UN RELOJ DEL SISTEMA QUE DICE DISPARATES: SI EL CÁLCULO LO LEYERA, LA SEGUNDA CORRIDA SALDRÍA DISTINTA
    horas = iter(np.random.default_rng(1).uniform(0, 1e6, 10_000_000))
    for nombre in ("monotonic", "time", "perf_counter"):
        monkeypatch.setattr(time, nombre, lambda: next(horas))
    segunda = _correr_demo()
    for campo in ("t", "simulado", "ordenado", "error_mm"):
        assert np.array_equal(getattr(primera, campo), getattr(segunda, campo)), campo
    assert (primera.error_max_mm, primera.error_final_mm, primera.topes) == (segunda.error_max_mm, segunda.error_final_mm, segunda.topes)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM11 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _correr_plan_por_la_guardia(enlace, reloj, plan):
    guardia = GuardiaDeSalida(enlace, ROBOT, reloj=reloj)
    emitir = guardia.enviar
    salidas = []
    for paso in plan:
        if paso.servos is not None:
            salidas.append(emitir(*paso.servos))
        reloj.t += (paso.ms if paso.ms is not None else ROBOT.movimiento.ms_por_paso) / 1000.0
    return guardia, salidas


def test_sm11a_las_ordenes_no_cambian():
    plan = plan_ir_y_volver(ROBOT, HOME, (500, 300, 1200))
    reloj_a, reloj_b = Reloj(), Reloj()
    sin = Enlace(ESP32Virtual([(j.servo.minimo, j.servo.maximo) for j in ROBOT.articulaciones]))
    con = enlace_con_motor(ROBOT, motores=("holgado",) * 3, reloj=reloj_b)
    _, salidas_sin = _correr_plan_por_la_guardia(sin, reloj_a, plan)
    guardia, salidas_con = _correr_plan_por_la_guardia(con, reloj_b, plan)
    assert len(salidas_sin) > 20
    assert salidas_con == salidas_sin                              # EL COMANDO Y LO QUE CONTESTÓ LA PLACA, ORDEN POR ORDEN
    assert con.dispositivo.historial == sin.dispositivo.historial
    assert not guardia.detenida


def test_sm11b_el_simulador_recibe_enteros():
    plan = plan_ir_y_volver(ROBOT, HOME, (500, 300, 1200))
    reloj = Reloj()
    con = enlace_con_motor(ROBOT, motores=("holgado",) * 3, reloj=reloj)
    _, _ = _correr_plan_por_la_guardia(con, reloj, plan)
    placa_ = con.dispositivo
    decimales = [p.servos for p in plan if p.servos is not None]
    assert any(abs(x - round(x)) > 0.01 for s in decimales for x in s), "control: el planeador sí entrega decimales"
    recibido = [o for _, o in placa_.ordenes]
    assert all(type(x) is int for o in recibido for x in o), recibido[:3]
    # LO QUE LLEGA ES EL REDONDEO A ENTERO DE LO QUE SALIÓ DEL PLANEADOR (NO SU TRUNCADO NI SU DECIMAL)
    esperado = [tuple(int(round(x)) for x in s) for s in decimales]
    assert recibido == esperado
    assert recibido != [tuple(int(x) for x in s) for s in decimales], "control: redondear no es lo mismo que truncar aquí"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM12 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _barrido(robot, inicio, orden, sin_topes=False, hasta=3.0, cada=0.002):
    reloj = Reloj()
    p = placa_con_motor(robot, reloj=reloj, postura_inicial=inicio)
    if sin_topes:
        p._sim.topes = False                   # SOLO PARA EL CONTROL: QUITA LO QUE LA PRUEBA DEMUESTRA QUE FUNCIONA
    t0 = reloj.t
    escribir(p, reloj, orden)
    muestras = []
    for k in range(1, int(hasta / cada) + 1):
        muestras.append(p.postura(t0 + k * cada))
    return np.array(muestras)


def test_sm12_el_tope_mecanico_detiene():
    # UN LAZO MUY POCO AMORTIGUADO Y UN MOTOR FUERTE: AL LLEGAR AL BORDE DEL RANGO SE PASA DE LARGO
    robot = con_motores(**{"simulacion.amortiguamiento.valor": 0.05, "simulacion.tiempo_integral_s.valor": 1.0})
    inicio, orden = (90.0, 100.0, 120.0), (90, 20, 120)         # HOMBRO: DE SERVO 100 AL 20, SU BORDE (min del archivo)
    libre = _barrido(robot, inicio, orden, sin_topes=True)
    assert libre[:, 1].min() < 20 - 2.0, "control: sin el tope, el hombro se pasa del rango"
    con_tope = _barrido(robot, inicio, orden)
    assert con_tope[:, 1].min() >= 20.0 - 1e-9, f"pasó el tope: {con_tope[:, 1].min()}"
    assert (con_tope[:, 1] == 20.0).any(), "control: sí llegó al tope"
    # LO MISMO EN EL OTRO EXTREMO DEL CODO (servo 0)
    codo = _barrido(robot, (90.0, 100.0, 60.0), (90, 100, 0))
    assert codo[:, 2].min() >= 0.0 - 1e-9 and (codo[:, 2] == 0.0).any()


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM13 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm13a_la_postura_inicial_es_un_dato():
    otra = con_motores(**{"simulacion.postura_inicial": [70, 100, 120]})
    p = placa_con_motor(otra, reloj=(reloj := Reloj()))
    assert np.allclose(p.postura(), (70, 100, 120), atol=1e-9)
    reloj.t += 5
    assert np.allclose(p.postura(), (70, 100, 120), atol=1e-6)    # Y LA SOSTIENE: NO ES UNA CAÍDA
    con_home = placa_con_motor(con_motores())
    assert np.allclose(con_home.postura(), HOME, atol=1e-9)       # SIN DECIR, HOME
    assert not np.allclose(con_home.postura(), p.postura())


def test_sm13b_la_primera_orden_se_recorre():
    robot = con_motores(**{"simulacion.postura_inicial": [0, 100, 120]})
    reloj = Reloj()
    p = placa_con_motor(robot, reloj=reloj)
    t0 = reloj.t
    escribir(p, reloj, (150, 100, 120))                             # LA PRIMERA ORDEN, A 150° DE DONDE ESTÁ EL BRAZO
    assert abs(p.postura(t0)[0] - 0.0) < 1e-9                       # EL BRAZO NO APARECE YA EN EL SITIO
    base = [p.postura(t0 + 0.001 * k)[0] for k in range(1, 1501)]
    llegada = next(k for k, b in enumerate(base) if b >= 140)       # ANTES DE LLEGAR NO HAY RETROCESO NI SALTO
    assert all(b >= a - 1e-9 for a, b in zip(base[:llegada], base[1:llegada])), "debía avanzar sin retroceder"
    assert sum(1 for b in base if 10 < b < 140) > 50, "debía pasar por el camino, no saltar"
    assert len({int(b // 10) for b in base if b < 140}) >= 13, "debía pasar por cada tramo de 10° del recorrido"
    assert abs(base[-1] - 150) < 1.0


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM14 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm14_inestable_se_detiene_y_lo_dice():
    # (1) UN PASO DE CÁLCULO DEMASIADO GRUESO PARA LA RIGIDEZ DEL LAZO
    with pytest.raises(SimulacionInestable, match="demasiado grueso"):
        placa_con_motor(con_motores(), paso_s=0.05)
    # (2) UN DATO NO FINITO
    malo = dataclasses.replace(ROBOT.motores["holgado"], par_max_nm=Dato(float("nan"), "supuesto", ""))
    with pytest.raises(SimulacionInestable, match="no es un número finito"):
        placa_con_motor(dataclasses.replace(con_motores(), motores={"holgado": malo}))
    # (3) UNA HORA QUE NO ES UNA HORA
    reloj = Reloj()
    p = placa_con_motor(con_motores(), reloj=reloj)
    reloj.t = float("inf")
    with pytest.raises(SimulacionInestable, match="no es una hora válida"):
        p.postura()
    # (4) EL CÁLCULO MISMO SE SALE DE CONTROL (PAR NO FINITO EN MEDIO DE LA CORRIDA): SE DETIENE SIN ENTREGAR CIFRAS
    modelo = placa_con_motor(con_motores()).modelo
    sim = SimuladorBrazo(modelo, (0.3, 0.5, -0.8), fuerzas=lambda q, v, z: ([float("nan")] * 3, [0.0] * 3))
    with pytest.raises(SimulacionInestable, match="no finitos"):
        sim.paso_rk4()


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SM15 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_sm15_el_ritmo_se_mantiene():
    # LOS TIEMPOS SE MIDEN EN TIEMPO DE PROCESADOR DE ESTE HILO (time.thread_time), NO DE RELOJ: EL CRITERIO ES CUÁNTO CUESTA
    # CALCULAR UN PASO, Y CON RELOJ DE PARED LA PRUEBA FALLABA SOLA CUANDO LA MÁQUINA ESTABA OCUPADA EN OTRA COSA (30-nov)
    robot = con_motores()
    reloj = Reloj()
    guardia, lectura = guardia_con_motor(robot, reloj)             # LA MISMA HORA PARA LA GUARDIA Y PARA LA PLACA
    emitir = guardia.enviar
    hora_inicial = lectura.hora_simulada
    tiempos, base, sentido = [], 90.0, 15
    for k in range(600):                         # 30 s A 50 ms POR PASO; LA BASE VA Y VIENE A 15° POR PASO (EL RITMO TOPE)
        reloj.t += 0.05
        if not 0 <= base + sentido <= 180:
            sentido = -sentido
        base += sentido
        t = time.thread_time()
        emitir(base, HOME[1], HOME[2])
        tiempos.append(time.thread_time() - t)
    assert not guardia.detenida
    assert len(lectura.ordenes) == 600
    assert lectura.hora_simulada - hora_inicial == pytest.approx(30.0, abs=1e-6), "la simulación debía avanzar los 30 s"
    p99 = float(np.percentile(tiempos, 99))
    assert p99 < 0.005, f"percentil 99 {p99 * 1000:.2f} ms, máximo {max(tiempos) * 1000:.2f} ms por paso de 50 ms (límite 5 ms)"
    assert statistics.median(tiempos) < 0.005
    # UN HUECO DE 60 s CON EL BRAZO EN REPOSO NO SE INTEGRA PASO A PASO
    quieta = placa_con_motor(robot, reloj=(otro := Reloj()))
    otro.t += 60.0
    t = time.thread_time()
    quieta.postura()
    assert time.thread_time() - t < 0.05
    assert np.allclose(quieta.postura(), HOME, atol=1e-6)         # Y SIGUE EN SU POSTURA
    assert quieta.hora_simulada == pytest.approx(otro.t)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F1: EL LAZO NO DEPENDE DEL PAR %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_f1_el_par_maximo_solo_recorta_no_cambia_el_lazo():
    """Dos motores que solo difieren en `par_max`, en un movimiento donde ninguno llega a su tope, dan la MISMA trayectoria."""
    posturas = []
    for par in (1000, 400):
        robot = con_motores(**{"motores.holgado.par_max_nm.valor": par})
        p, reloj = placa(robot)
        t0 = reloj.t
        for k, orden in enumerate(((90, 46, 46), (90, 47, 46), (91, 47, 47), (91, 46, 47))):
            reloj.t = t0 + 0.05 * (k + 1)
            escribir(p, reloj, orden)
        posturas.append([p.postura(t0 + 0.2 + 0.002 * k) for k in range(1000)])
        assert max(p.tiempo_tope_par) == 0 and max(p.tiempo_tope_vel) == 0, f"con {par} N·m el motor topó: el movimiento no sirve"
        assert max(abs(x) for fila in posturas[-1] for x in np.array(fila) - np.array(HOME)) > 0.3, "control: el brazo sí se movió"
    assert np.allclose(posturas[0], posturas[1], atol=1e-9, rtol=0)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F5: UNA PAUSA LARGA NO CONGELA NADA %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_f5a_un_motor_ahogado_llega_al_reposo_y_la_deteccion_no_toca_nada():
    robot = con_motores(("sin_par",) * 3, **{"simulacion.escenario": "pesado"})
    p, reloj = placa(robot, ("sin_par",) * 3, "pesado")
    ir_a(p, reloj, PEDIDO_SIN_PAR)
    reloj.t += 5.0
    p.postura()                                    # CAÍDO CONTRA SUS TOPES MECÁNICOS, CON EL PAR AL MÁXIMO
    antes = (tuple(p.tiempo_tope_par), tuple(p.tiempo_tope_vel), tuple(p.en_tope), p._sim.q, p._sim.z)
    assert p._en_reposo() and p._en_reposo(), "un brazo caído contra sus topes está en reposo"
    assert (tuple(p.tiempo_tope_par), tuple(p.tiempo_tope_vel), tuple(p.en_tope), p._sim.q, p._sim.z) == antes   # SIN EFECTOS
    reloj.t += 60.0
    t = time.thread_time()
    p.postura()
    assert time.thread_time() - t < 0.05, "60 s de pausa de un brazo en reposo no se integran paso a paso"


def test_f5b_la_placa_de_la_aplicacion_pone_al_dia_solo_un_tramo(monkeypatch):
    monkeypatch.delenv("ROBOT_PUERTO", raising=False)
    # (1) EL CAMINO DE LA APLICACIÓN: abrir_enlace. MOTOR AHOGADO, ESCENARIO PESADO, PAUSA DE 600 s
    robot = con_motores(("sin_par",) * 3, **{"simulacion.escenario": "pesado"})
    reloj = Reloj()
    enlace = abrir_enlace(robot=robot, reloj=reloj)
    placa_app = enlace.dispositivo
    assert placa_app._tope_puesta_al_dia == robot.simulacion.puesta_al_dia_s == 3.0
    guardia = GuardiaDeSalida(enlace, robot, reloj=reloj)
    for paso in tramo_articular(robot, HOME, PEDIDO_SIN_PAR):
        reloj.t += 0.05
        guardia.enviar(*paso.servos)
    reloj.t += 600.0
    t = time.thread_time()
    placa_app.postura()
    assert time.thread_time() - t < 0.4, "una pausa de 10 minutos congeló la pantalla"
    assert placa_app.hora_simulada == pytest.approx(reloj.t)
    # (2) UN MOTOR TAN LENTO QUE NUNCA LLEGA AL REPOSO EN LA PAUSA: LA DE LA APLICACIÓN SE PONE AL DÍA SOLO UN TRAMO Y CUENTA EL SALTO
    lentisimo = con_motores(("lentisimo",) * 3, nuevos={"lentisimo": ("lento", {"velocidad_max_grados_s": 0.1})})
    reloj = Reloj()
    app = placa_con_motor(lentisimo, motores=("lentisimo",) * 3, reloj=reloj, puesta_al_dia_s=3.0)
    escribir(app, reloj, (90, 60, 60))
    reloj.t += 600.0
    t = time.thread_time()
    app.postura()
    assert time.thread_time() - t < 0.4
    assert app.saltos_con_movimiento == 1, "el brazo seguía moviéndose cuando se saltó el resto de la pausa"
    # (3) LA EXACTA (REPORTE Y PRUEBAS) NO LLEVA TOPE: UN MOTOR MUY LENTO QUE NECESITA 20 s LLEGA AUNQUE NO RECIBA NADA EN MEDIO
    lento20 = con_motores(("m20",) * 3, nuevos={"m20": ("lento", {"velocidad_max_grados_s": 7.5})})   # 20 s PARA 150°
    reloj = Reloj()
    exacta = placa_con_motor(lento20, motores=("m20",) * 3, reloj=reloj, postura_inicial=INICIO_BASE)
    assert exacta._tope_puesta_al_dia is None
    exacta.write("150,46,46\n")
    reloj.t += 25.0                                                # NINGUNA ORDEN EN MEDIO
    assert abs(exacta.postura()[0] - 150) < 1.0
    assert exacta.saltos_con_movimiento == 0


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F8: QUÉ SIGNIFICA «TOPÓ» %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_f8_un_motor_debil_arrastrado_por_la_gravedad_sale_como_falto_de_par():
    """Con 5 N·m y un tope de 20°/s, el brazo pesado cae arrastrando al motor hasta su velocidad tope: el motor FRENA (la
    gravedad lo arrastra), así que lo que falta es par, no velocidad."""
    debil = con_motores(("debil",) * 3, nuevos={"debil": ("sin_par", {"velocidad_max_grados_s": 20.0})})
    p, reloj = placa(debil, ("holgado", "debil", "holgado"), "pesado", postura_inicial=(90.0, 150.0, 180.0))
    reloj.t += 3.0
    p.postura()
    assert p.topo()[1] == (True, False), (p.tiempo_tope_par, p.tiempo_tope_vel)
    assert p.tiempo_tope_vel[1] == 0.0 or p.tiempo_tope_par[1] > 5 * p.tiempo_tope_vel[1]


def test_f8_a_velocidad_tope_las_otras_se_resuelven_con_esa_quieta():
    modelo = placa_con_motor(con_motores()).modelo
    q, vmax = (0.3, 0.9, -0.8), (1.0, 1.5, 2.0)
    v = (0.0, 1.5, 0.0)                                            # EL HOMBRO, A SU VELOCIDAD TOPE
    tau = (0.0, 500.0, 40.0)                                       # EMPUJÁNDOLO MÁS: NO PUEDE ACELERAR
    libre = modelo.aceleraciones(q[1], q[2], *v, *tau)
    con_tope = modelo.aceleraciones_con_topes(q, v, tau, topes=False, vmax=vmax)
    esperado = modelo.aceleraciones(q[1], q[2], *v, *tau, bloq2=True)
    assert con_tope == esperado and con_tope[1] == 0.0
    assert con_tope[2] != (libre[0], 0.0, libre[2])[2], "el codo debe resolverse con el hombro quieto, no con su aceleración libre"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% F3: INESTABLE A MEDIA CORRIDA %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def test_f3_inestable_a_media_corrida_sale_como_inestable_no_como_orden_negada(monkeypatch):
    from cosechador.hardware import motor
    from cosechador.simular import simular
    original = motor.ESP32ConMotor._un_paso
    cuenta = {"pasos": 0}

    def se_sale_de_control(self, paso):
        cuenta["pasos"] += 1
        if cuenta["pasos"] > 800:                                  # A MEDIA CORRIDA, DENTRO DE UN `write` DE LA GUARDIA
            raise SimulacionInestable("la simulación se salió de control a media corrida")
        return original(self, paso)

    monkeypatch.setattr(motor.ESP32ConMotor, "_un_paso", se_sale_de_control)
    plan = plan_ir_y_volver(ROBOT, HOME, (500, 300, 1200))
    with pytest.raises(SimulacionInestable, match="a media corrida"):
        simular(ROBOT, plan, ("holgado",) * 3, "pesado")
    assert cuenta["pasos"] > 800
