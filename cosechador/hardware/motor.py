"""La placa virtual CON MOTOR: lo que de verdad haría un brazo que pesa, movido por motores de par y velocidad limitados.

`ESP32Virtual` (enlace.py) cumple cada orden al instante. Esta placa reusa SU análisis de la línea de texto (mismos
mensajes, mismo `historial`) pero en vez de poner los ángulos en la posición, los convierte en la ORDEN de cada motor y
deja que el brazo (robot/dinamica.py) se mueva como pueda.

Por articulación:
- objetivo = el último ángulo ENTERO aceptado (lo único que le llega a la placa real), aplicado tras `retraso_s`;
- lazo de posición genérico: par = Kp·e + Ki·∫e − Kd·q', recortado a ±par_max, con anti-saturación del integral.
  El lazo es IGUAL para todos los motores (se define por su frecuencia natural; el par máximo solo recorta):
  Kp = ω²·I, Kd = 2·ζ·ω·I con I la inercia del brazo recto; Ki = Kp / tiempo integral (robot/dinamica.py);
- tope duro de velocidad, y topes mecánicos duros en el rango de su servo (dinamica.py).

El tiempo: nada de reloj del sistema dentro del cálculo. El reloj (inyectable) solo dice «ahora» en cada `write` y en
cada consulta de la postura; entre una hora y la siguiente la simulación avanza con pasos fijos. Si el brazo está en
reposo y sin órdenes pendientes, el hueco se salta sin integrar.

Dos placas: la EXACTA (`placa_con_motor`, `guardia_con_motor`: la del reporte y las pruebas) integra todo el tiempo que pasa;
la de la APLICACIÓN (`abrir_enlace`) lleva además un tope, `puesta_al_dia_s`: si entre dos órdenes pasó más que eso, integra
solo ese tramo y salta el resto conservando el estado (así una pausa larga no congela la pantalla).
"""
import heapq
import math
import time
from collections import deque
from dataclasses import dataclass

from cosechador.robot.dinamica import (INERCIA_MINIMA, UMBRAL_RIGIDEZ, Masas, ModeloBrazo, SimuladorBrazo, SimulacionInestable,
                                       angulos_del_modelo, frecuencia_maxima, ganancias_del_lazo, problemas_del_lazo,
                                       servos_del_modelo)

from .enlace import Enlace, ESP32Virtual
from .guardia import GuardiaDeSalida

TOLERANCIA_REPOSO = 1e-7      # rad, rad/s, rad/s2: POR DEBAJO DE ESTO, EL BRAZO NO SE MUEVE (SE SALTA EL TIEMPO)
REVISION_REPOSO_S = 0.05      # CADA CUÁNTO TIEMPO SIMULADO SE PREGUNTA SI YA SE QUEDÓ QUIETO
TOPE_PAR_S = 0.1              # TIEMPO EN EL TOPE DE PAR (O DE VELOCIDAD) DESDE EL QUE SE DICE «ESE MOTOR TOPÓ»
SUBPASOS_MAXIMOS = 64         # LO MÁS QUE SE PARTE UN PASO CUANDO LA INERCIA DE LA BASE SE CASI ANULA
TRAZA_MAXIMA = 200_000        # FILAS: LA TRAZA ES ACOTADA, LA MÁS ANTIGUA SE TIRA


@dataclass(frozen=True)
class Lazo:
    """Ganancias del lazo de cada articulación, ya calculadas (en unidades del modelo: N·m, rad, rad/s)."""
    kp: tuple
    ki: tuple
    kd: tuple
    par_max: tuple
    vel_max: tuple      # rad/s
    retraso: tuple      # s


def calcular_lazo(modelo, motores, frecuencia_hz, amortiguamiento, tiempo_integral_s):
    """Las ganancias (iguales para todos los motores) y los datos de cada motor, ya en unidades del modelo."""
    kp, ki, kd = ganancias_del_lazo(modelo, frecuencia_hz, amortiguamiento, tiempo_integral_s)
    return Lazo(kp=kp, ki=ki, kd=kd, par_max=tuple(float(m.par_max_nm.valor) for m in motores),
                vel_max=tuple(math.radians(m.velocidad_max_grados_s.valor) for m in motores),
                retraso=tuple(float(m.retraso_s.valor) for m in motores))


class ESP32ConMotor(ESP32Virtual):
    """ESP32Virtual con un brazo simulado detrás. Ver el encabezado del módulo."""

    nombre = "ESP32 virtual con motor"

    def __init__(self, robot, escenario, motores, lazo_datos, postura_inicial, reloj=time.monotonic, paso_s=0.001,
                 traza=False, traza_cada_s=0.01, puesta_al_dia_s=None, traza_maxima=TRAZA_MAXIMA):
        """robot: el Robot; escenario: un `config.Escenario`; motores: un `config.Motor` por articulación;
        lazo_datos: (frecuencia_hz, amortiguamiento, tiempo_integral_s) como números; postura_inicial: ángulos de servo.
        puesta_al_dia_s: None = placa exacta; un número = la de la aplicación (ver el encabezado del módulo)."""
        super().__init__([(j.servo.minimo, j.servo.maximo) for j in robot.articulaciones])
        self.robot = robot
        self.reloj = reloj
        self.paso_s = float(paso_s)
        self.escenario = escenario
        self.motores = tuple(motores)
        frecuencia, zeta, ti = lazo_datos
        self._comprobar_datos(frecuencia, zeta, ti, postura_inicial, puesta_al_dia_s)
        self.modelo = ModeloBrazo(robot, Masas.desde_escenario(escenario))
        problema = problemas_del_lazo(self.modelo, frecuencia, zeta, ti, self.paso_s)
        if problema is not None:
            raise SimulacionInestable(f"{problema[1][0].upper()}{problema[1][1:]}.")
        self.lazo = calcular_lazo(self.modelo, self.motores, frecuencia, zeta, ti)
        self._m11_recto = self.modelo.inercia_con_brazo_recto()[0]
        self._tope_puesta_al_dia = puesta_al_dia_s
        self.saltos_con_movimiento = 0     # VECES QUE LA PLACA DE LA APLICACIÓN SALTÓ UNA PAUSA CON EL BRAZO TODAVÍA MOVIÉNDOSE
        q0 = angulos_del_modelo(robot, postura_inicial)
        self._objetivo = list(q0)          # LO QUE PIDE CADA MOTOR AHORA (RADIANES DEL MODELO)
        t0 = self._hora(reloj())
        # LA POSTURA INICIAL SE SOSTIENE: EL INTEGRAL ARRANCA EN LO QUE PIDE LA GRAVEDAD (SI EL MOTOR PUEDE DARLO)
        _, g2, g3 = self.modelo.gravedad(q0[1], q0[2])
        z0 = tuple(max(-p / k, min(p / k, g / k)) for g, k, p in
                   zip((0.0, g2, g3), self.lazo.ki, self.lazo.par_max))
        self._sim = SimuladorBrazo(self.modelo, q0, z0=z0, vmax=self.lazo.vel_max, fuerzas=self._fuerzas,
                                   paso=self.paso_s)
        self._sim.t = t0
        self._pendientes = []              # (hora, n, articulación, ángulo del modelo)
        self._n = 0
        self.ordenes = []                  # [(hora, ángulos enteros)]: LO QUE LLEGÓ A LA PLACA, PARA COMPARAR
        self.tiempo_tope_par = [0.0, 0.0, 0.0]
        self.tiempo_tope_vel = [0.0, 0.0, 0.0]
        self.en_tope = [None, None, None]  # AL FINAL DEL ÚLTIMO PASO: None, "par" o "velocidad", POR ARTICULACIÓN
        self.filas_tiradas = 0             # FILAS DE LA TRAZA QUE SU TOPE OBLIGÓ A TIRAR
        self.traza = deque(maxlen=traza_maxima) if traza else None
        self._traza_cada = float(traza_cada_s)
        self._proxima_traza = t0
        self._anotar_traza()

    # -- comprobaciones ------------------------------------------------------------------------------------------
    def _hora(self, ahora):
        if isinstance(ahora, bool) or not isinstance(ahora, (int, float)) or not math.isfinite(ahora):
            raise SimulacionInestable(f"El reloj devolvió {ahora!r}, que no es una hora válida: no se simula.")
        return float(ahora)

    def _comprobar_datos(self, frecuencia, zeta, ti, postura, puesta_al_dia_s):
        datos = [self.paso_s, frecuencia, zeta, ti, *postura]
        for m in self.motores:
            datos += [m.par_max_nm.valor, m.velocidad_max_grados_s.valor, m.retraso_s.valor]
        e = self.escenario
        datos += [e.kg_por_metro.valor, e.motor_codo_kg.valor, e.herramienta_kg.valor, e.fruto_kg.valor]
        if puesta_al_dia_s is not None:
            datos.append(puesta_al_dia_s)
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in datos):
            raise SimulacionInestable("Un dato de la simulación no es un número finito: no se simula.")
        if not (self.paso_s > 0 and frecuencia > 0 and zeta > 0 and ti > 0) or (puesta_al_dia_s is not None and puesta_al_dia_s <= 0):
            raise SimulacionInestable("El paso de cálculo, la frecuencia del lazo, el amortiguamiento, el tiempo integral y la "
                                      "puesta al día deben ser mayores que 0.")
        if len(self.motores) != self.robot.gdl:
            raise SimulacionInestable(f"Hacen falta {self.robot.gdl} motores y llegaron {len(self.motores)}.")
        for m in self.motores:
            if not (m.par_max_nm.valor > 0 and m.velocidad_max_grados_s.valor > 0 and m.retraso_s.valor >= 0):
                raise SimulacionInestable("Un motor trae par o velocidad que no son mayores que 0, o un retraso negativo.")

    # -- el lazo de cada motor -----------------------------------------------------------------------------------
    def _par_del_lazo(self, q, v, z):
        """(par, dz, recortado) por articulación. NO tiene efectos secundarios: lo llaman el integrador, la detección de
        reposo y la cuenta de topes."""
        lz, obj = self.lazo, self._objetivo
        par, dz, recortado = [], [], []
        for i in (0, 1, 2):
            e = obj[i] - q[i]
            u = lz.kp[i] * e + lz.ki[i] * z[i] - lz.kd[i] * v[i]
            pm = lz.par_max[i]
            if u >= pm:
                u, corte = pm, True
            elif u <= -pm:
                u, corte = -pm, True
            else:
                corte = False
            # ANTI-SATURACIÓN: NO SE ACUMULA EL INTEGRAL CONTRA UN TOPE NI MÁS ALLÁ DE LO QUE EL MOTOR PUEDE DAR
            zi = lz.ki[i] * z[i]
            contra_el_tope = corte and e * u > 0
            dz.append(0.0 if contra_el_tope or (zi >= pm and e > 0) or (zi <= -pm and e < 0) else e)
            par.append(u)
            recortado.append(corte)
        return par, dz, recortado

    def _fuerzas(self, q, v, z):
        par, dz, _ = self._par_del_lazo(q, v, z)
        return par, dz

    # -- el tiempo -----------------------------------------------------------------------------------------------
    def avanzar_hasta(self, ahora):
        """Lleva la simulación hasta la hora `ahora` (no retrocede). Aplica las órdenes cuando les toca. En la placa de la
        aplicación, un hueco más largo que `puesta_al_dia_s` se integra solo hasta ese tramo y el resto se salta."""
        meta = self._hora(ahora)
        sim, tope = self._sim, self._tope_puesta_al_dia
        if tope is not None and meta - sim.t > tope + 1e-12:
            self._avanzar(sim.t + tope)
            if not self._en_reposo():
                self.saltos_con_movimiento += 1
            while self._pendientes and self._pendientes[0][0] <= meta:       # LAS ÓRDENES DEL TRAMO SALTADO YA LLEGARON
                _, _, i, angulo = heapq.heappop(self._pendientes)
                self._objetivo[i] = angulo
            sim.t = meta
            self._anotar_traza()
            return sim.t
        return self._avanzar(meta)

    def _avanzar(self, meta):
        sim = self._sim
        while meta - sim.t > 1e-12:
            hasta = meta if not self._pendientes else min(meta, self._pendientes[0][0])
            if hasta - sim.t > 1e-12:
                self._integrar(hasta - sim.t)
            while self._pendientes and self._pendientes[0][0] <= sim.t + 1e-12:
                _, _, i, angulo = heapq.heappop(self._pendientes)
                self._objetivo[i] = angulo
        return sim.t

    def _integrar(self, duracion):
        """Avanza `duracion` s con pasos fijos (el último, más corto). Si el brazo se queda quieto, salta el resto."""
        sim, h = self._sim, self.paso_s
        fin = sim.t + duracion
        revisar = sim.t + REVISION_REPOSO_S
        while fin - sim.t > 1e-12:
            paso = min(h, fin - sim.t)
            self._un_paso(paso)
            if sim.t >= revisar:
                revisar = sim.t + REVISION_REPOSO_S
                if self._en_reposo():
                    sim.t = fin      # NADA SE MUEVE Y NADA VA A CAMBIAR: SE SALTA EL HUECO (EL ESTADO NO CAMBIA)
                    break
        self._anotar_traza()

    def _un_paso(self, paso):
        sim, modelo, lz = self._sim, self.modelo, self.lazo
        partes = 1
        q = sim.q
        c2, c23 = math.cos(q[1]), math.cos(q[1] + q[2])
        m11 = modelo.a_ * c2 * c2 + 2 * modelo.h * c2 * c23 + modelo.i3 * c23 * c23
        if m11 < 0.2 * self._m11_recto:      # CERCA DE LA SINGULARIDAD DE LA BASE: LAZO MÁS RÍGIDO
            m11 = max(m11, INERCIA_MINIMA)
            rigidez = paso * frecuencia_maxima(lz.kp[0], lz.kd[0], m11)
            partes = max(1, math.ceil(rigidez / UMBRAL_RIGIDEZ))
            if partes > SUBPASOS_MAXIMOS:
                raise SimulacionInestable("Con el brazo casi recto hacia arriba la inercia de la base se anula y el lazo "
                                          "se vuelve demasiado rígido para el paso de cálculo: se detiene la simulación.")
        sub = paso / partes
        for _ in range(partes):
            sim.paso_rk4(sub)
        # QUÉ FRENA A CADA MOTOR AL FINAL DEL PASO: A SU VELOCIDAD TOPE Y EMPUJANDO EN EL SENTIDO DEL MOVIMIENTO, LA VELOCIDAD;
        # CON EL PAR RECORTADO POR DEBAJO DE ESA VELOCIDAD, O A VELOCIDAD TOPE PERO FRENANDO (LA GRAVEDAD LO ARRASTRA), EL PAR
        par, _, recortado = self._par_del_lazo(sim.q, sim.v, sim.z)
        vmax = lz.vel_max
        for i in (0, 1, 2):
            a_tope = abs(sim.v[i]) >= vmax[i] * (1 - 1e-9)
            if a_tope and par[i] * sim.v[i] > 0:
                self.en_tope[i] = "velocidad"
                self.tiempo_tope_vel[i] += paso
            elif recortado[i]:
                self.en_tope[i] = "par"
                self.tiempo_tope_par[i] += paso
            else:
                self.en_tope[i] = None
        if self.traza is not None and sim.t >= self._proxima_traza:
            self._anotar_traza()

    def _en_reposo(self):
        """¿Quieto y sin nada que lo vaya a mover? Velocidad, aceleración y cambio del integral, todos casi cero."""
        sim = self._sim
        if any(abs(x) > TOLERANCIA_REPOSO for x in sim.v):
            return False
        par, dz = self._fuerzas(sim.q, sim.v, sim.z)
        a = self.modelo.aceleraciones_con_topes(sim.q, sim.v, par, sim.fijas, sim.topes, sim.vmax)
        return all(abs(x) <= TOLERANCIA_REPOSO for x in a) and all(abs(x) <= TOLERANCIA_REPOSO for x in dz)

    # -- la placa ------------------------------------------------------------------------------------------------
    def write(self, datos):
        """Como la placa virtual de siempre, pero cada orden aceptada se vuelve la orden de un motor."""
        ahora = self._hora(self.reloj())
        self.avanzar_hasta(ahora)
        antes = len(self.historial)
        escrito = super().write(datos)
        for angulos in self.historial[antes:]:
            self.ordenes.append((ahora, angulos))
            for i, (angulo, theta) in enumerate(zip(angulos, angulos_del_modelo(self.robot, angulos))):
                self._n += 1
                heapq.heappush(self._pendientes, (ahora + self.lazo.retraso[i], self._n, i, theta))
        return escrito

    # -- lo que se puede preguntar --------------------------------------------------------------------------------
    def postura(self, ahora=None):
        """Ángulos de servo (grados) del brazo simulado a la hora `ahora` (por omisión, la del reloj)."""
        self.avanzar_hasta(self.reloj() if ahora is None else ahora)
        return servos_del_modelo(self.robot, self._sim.q)

    @property
    def hora_simulada(self):
        return self._sim.t

    @property
    def velocidades(self):
        """Velocidad de cada articulación del brazo simulado (grados/s, en el sentido del servo)."""
        return tuple(j.servo.signo * math.degrees(v) for v, j in zip(self._sim.v, self.robot.articulaciones))

    def topo(self, umbral_s=TOPE_PAR_S):
        """Por articulación: (topó en par, topó en velocidad), con más de `umbral_s` segundos en el tope."""
        return tuple((p > umbral_s, v > umbral_s) for p, v in zip(self.tiempo_tope_par, self.tiempo_tope_vel))

    def _anotar_traza(self):
        sim = self._sim
        if self.traza is None or (self.traza and self.traza[-1][0] >= sim.t):
            return
        if len(self.traza) == self.traza.maxlen:
            self.filas_tiradas += 1
        self.traza.append((sim.t, servos_del_modelo(self.robot, sim.q), self.velocidades))
        self._proxima_traza = sim.t + self._traza_cada


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% ARMADO A PARTIR DEL ARCHIVO DEL ROBOT %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def postura_inicial_de(robot):
    """La postura inicial declarada en `simulacion`: «home» es la postura de HOME del robot."""
    pedida = robot.simulacion.postura_inicial
    if pedida == "home":
        if robot.postura_home is None:
            raise SimulacionInestable("La postura inicial es «home», pero este robot no tiene postura de HOME "
                                      "(sin solver). Escribe los ángulos de servo en 'simulacion.postura_inicial'.")
        return tuple(robot.postura_home)
    return tuple(pedida)


def placa_con_motor(robot, motores=None, escenario=None, reloj=time.monotonic, postura_inicial=None, paso_s=None,
                    traza=False, puesta_al_dia_s=None, traza_maxima=TRAZA_MAXIMA):
    """Arma la placa con motor con los datos del archivo del robot. Cada argumento, si se da, pisa al archivo:
    `motores` (nombres, uno por articulación), `escenario` (nombre), `postura_inicial`, `paso_s`. Sin `puesta_al_dia_s`
    la placa es EXACTA (integra todo el tiempo que pasa)."""
    sim = robot.simulacion
    nombres = tuple(motores) if motores is not None else sim.motores
    if not nombres:
        raise SimulacionInestable("No hay motores elegidos: 'simulacion.motores' está ausente.")
    desconocidos = [n for n in nombres if n not in robot.motores]
    if desconocidos:
        raise SimulacionInestable(f"No existe el motor {desconocidos[0]!r} en 'motores' del archivo del robot.")
    nombre_esc = escenario or sim.escenario or next(iter(robot.masas), None)
    if nombre_esc not in robot.masas:
        raise SimulacionInestable(f"No existe el escenario de masas {nombre_esc!r} en 'masas' del archivo del robot.")
    return ESP32ConMotor(robot, robot.masas[nombre_esc], [robot.motores[n] for n in nombres],
                         (sim.frecuencia_lazo_hz.valor, sim.amortiguamiento.valor, sim.tiempo_integral_s.valor),
                         postura_inicial if postura_inicial is not None else postura_inicial_de(robot),
                         reloj=reloj, paso_s=paso_s if paso_s is not None else sim.paso_ms / 1000.0, traza=traza,
                         puesta_al_dia_s=puesta_al_dia_s, traza_maxima=traza_maxima)


def enlace_con_motor(robot, **argumentos):
    """Lo mismo que `placa_con_motor`, ya envuelto en el Enlace que usa la interfaz (y la guardia)."""
    return Enlace(placa_con_motor(robot, **argumentos))


class LecturaDePlaca:
    """Lo que el reporte puede hacer con la placa con motor: LEERLA y dejar pasar el tiempo. No tiene `write`: quien
    simula no tiene en la mano una placa a la que se le pueda escribir sin pasar por la guardia."""

    __slots__ = ("_placa",)

    def __init__(self, placa):
        object.__setattr__(self, "_placa", placa)

    def __setattr__(self, nombre, valor):
        raise AttributeError("LecturaDePlaca es de solo lectura")

    @property
    def traza(self):
        return list(self._placa.traza) if self._placa.traza is not None else []

    @property
    def ordenes(self):
        return list(self._placa.ordenes)

    @property
    def tiempo_tope_par(self):
        return tuple(self._placa.tiempo_tope_par)

    @property
    def tiempo_tope_vel(self):
        return tuple(self._placa.tiempo_tope_vel)

    @property
    def en_tope(self):
        return tuple(self._placa.en_tope)

    @property
    def velocidades(self):
        return self._placa.velocidades

    @property
    def hora_simulada(self):
        return self._placa.hora_simulada

    @property
    def filas_tiradas(self):
        return self._placa.filas_tiradas

    def topo(self, umbral_s=TOPE_PAR_S):
        return self._placa.topo(umbral_s)

    def postura(self, ahora=None):
        return self._placa.postura(ahora)

    def avanzar_hasta(self, ahora):
        return self._placa.avanzar_hasta(ahora)


def guardia_con_motor(robot, reloj, **argumentos):
    """(guardia, lectura): la guardia de salida YA PUESTA delante de la placa con motor, con el mismo reloj las dos.

    Es lo único que recibe quien simula fuera de hardware/ (simular.py): manda por la guardia y solo LEE de la placa
    (`LecturaDePlaca`: traza, topes, órdenes recibidas). Así nadie fuera de este paquete tiene en la mano un enlace sin guardia
    (GS12) ni una placa a la que se le pueda escribir.
    """
    placa = placa_con_motor(robot, reloj=reloj, **argumentos)
    return GuardiaDeSalida(Enlace(placa), robot, reloj=reloj), LecturaDePlaca(placa)
