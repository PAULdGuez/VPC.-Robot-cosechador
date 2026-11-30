"""Dinámica del brazo 3R: M(q)·q'' + c(q, q') + g(q) = par, en forma cerrada y con flotantes de Python (rápida).

Quién lo lee y cuándo: la placa virtual con motor (hardware/motor.py) cada vez que avanza el tiempo, y las
pruebas del modelo (SM6). La cuenta sale del mismo modelo que `datos/scripts/pares` (hecha con SymPy fuera del producto): aquí
solo queda su forma cerrada, que se comprueba contra esa cuenta y contra la cinemática del proyecto.

Ángulos del modelo = los de la tabla DH, en radianes: q1 la base, q2 la elevación del brazo sobre la horizontal
y q3 el antebrazo respecto al brazo. Unidades: m, kg, s, N·m. La posición de la base no entra en M ni en g.

Qué hay: cada eslabón es una barra uniforme (kg_por_metro × largo); el motor del codo es una masa puntual en el codo;
la herramienta, una masa puntual a la mitad de su largo; el fruto, una masa puntual en la punta.

Límites del modelo (declarados, no escondidos): sin fricción, sin holgura, sin flexión, eslabones de grosor cero
(sin inercia propia alrededor de su eje) y, por eso, la inercia de la base se queda en un piso `INERCIA_MINIMA`
cuando el brazo está recto hacia arriba (con grosor cero valdría cero y la aceleración se iría al infinito).
Solo vale para la forma que ya valida el solver `antropomorfico_3r`.
"""
import math
from dataclasses import dataclass

from .cinematica import servo_a_dh
from .config import ErrorConfiguracion, validar_forma_del_modelo

GRAVEDAD = 9.81            # m/s2
INERCIA_MINIMA = 0.01      # kg·m2: PISO DE LA INERCIA DE LA BASE (VER EL ENCABEZADO); 1/160 de lo que ve con el brazo recto
PASO_POR_OMISION = 0.001   # s: PASO DEL INTEGRADOR RK4
UMBRAL_RIGIDEZ = 2.0       # h·λ MÁXIMO QUE SE ACEPTA: RK4 ES ESTABLE HASTA ≈2.78
MARGEN_INTEGRAL = 3.0      # Kd·Kp / (I·Ki) MÍNIMO: UN PID SOBRE UNA INERCIA ES ESTABLE CON MÁS DE 1; AQUÍ SE EXIGE HOLGURA


class SimulacionInestable(RuntimeError):
    """La simulación no se puede confiar: valores no finitos, o un paso de cálculo demasiado grueso para el lazo."""


@dataclass(frozen=True)
class Masas:
    """Las cuatro cifras de masa de un escenario, ya como números (kg/m y kg)."""
    kg_por_metro: float
    motor_codo_kg: float
    herramienta_kg: float
    fruto_kg: float

    @classmethod
    def desde_escenario(cls, escenario):
        """Las masas de un `config.Escenario` (cada cifra trae su origen; aquí solo importa el valor)."""
        return cls(escenario.kg_por_metro.valor, escenario.motor_codo_kg.valor, escenario.herramienta_kg.valor,
                   escenario.fruto_kg.valor)


class ModeloBrazo:
    """M, c y g del brazo, y su energía. `robot` solo aporta la geometría (a2, a3, herramienta) y los rangos de servo."""

    def __init__(self, robot, masas, g=GRAVEDAD):
        validar_forma_del_modelo(robot)
        self.robot = robot
        self.masas = masas
        self.g = float(g)
        a2 = robot.articulaciones[1].a / 1000.0
        a3 = robot.articulaciones[2].a / 1000.0
        largo = robot.efector.largo / 1000.0
        lam = masas.kg_por_metro
        me, mh, mp = masas.motor_codo_kg, masas.herramienta_kg, masas.fruto_kg
        self.a2, self.a3, self.largo = a2, a3, largo
        # ESLABÓN 2 RESPECTO AL HOMBRO: BARRA + MOTOR DEL CODO (EN EL CODO)
        m2 = lam * a2
        s2 = m2 * a2 / 2 + me * a2
        i2 = m2 * a2 ** 2 / 3 + me * a2 ** 2
        # ESLABÓN 3 RESPECTO AL CODO: BARRA + HERRAMIENTA (A MEDIO LARGO) + FRUTO (EN LA PUNTA)
        m3 = lam * a3
        self.m3t = m3 + mh + mp
        self.s3 = m3 * a3 / 2 + mh * (a3 + largo / 2) + mp * (a3 + largo)
        self.i3 = m3 * a3 ** 2 / 3 + mh * (a3 + largo / 2) ** 2 + mp * (a3 + largo) ** 2
        self.a_ = i2 + self.m3t * a2 ** 2           # (I2 + m3t·a2²)
        self.h = a2 * self.s3
        self.s2t = s2 + self.m3t * a2                # LO QUE MULTIPLICA c2 EN g2
        # RANGOS MECÁNICOS EN ÁNGULOS DEL MODELO (RADIANES): theta = signo·(servo − offset)
        self.limites = []
        for j in robot.articulaciones:
            lo = j.servo.signo * (j.servo.minimo - j.servo.offset)
            hi = j.servo.signo * (j.servo.maximo - j.servo.offset)
            self.limites.append((math.radians(min(lo, hi)), math.radians(max(lo, hi))))
        self.limites = tuple(self.limites)

    # -- cantidades por separado ---------------------------------------------------------------------------------
    def inercia(self, q2, q3):
        """(M11, M22, M23, M33). M12 = M13 = 0 (la base no se acopla con las otras dos)."""
        c2, c3 = math.cos(q2), math.cos(q3)
        c23 = math.cos(q2 + q3)
        h, i3 = self.h, self.i3
        return (self.a_ * c2 * c2 + 2 * h * c2 * c23 + i3 * c23 * c23,
                self.a_ + i3 + 2 * h * c3, i3 + h * c3, i3)

    def inercia_con_brazo_recto(self):
        """Lo que ve cada articulación con el brazo estirado y horizontal: (hombro y base, codo)."""
        m11, m22, _, m33 = self.inercia(0.0, 0.0)
        return m11, m22, m33

    def gravedad(self, q2, q3):
        """(g1, g2, g3) en N·m."""
        c2, c23 = math.cos(q2), math.cos(q2 + q3)
        return 0.0, self.g * (self.s2t * c2 + self.s3 * c23), self.g * self.s3 * c23

    def coriolis(self, q2, q3, v1, v2, v3):
        """(c1, c2, c3) por símbolos de Christoffel."""
        s2, c2, s3 = math.sin(q2), math.cos(q2), math.sin(q3)
        s23, c23 = math.sin(q2 + q3), math.cos(q2 + q3)
        h, i3 = self.h, self.i3
        d112 = -2 * self.a_ * c2 * s2 - 2 * h * (s2 * c23 + c2 * s23) - 2 * i3 * c23 * s23
        d113 = -2 * h * c2 * s23 - 2 * i3 * c23 * s23
        return (d112 * v1 * v2 + d113 * v1 * v3,
                -0.5 * d112 * v1 * v1 - 2 * h * s3 * v2 * v3 - h * s3 * v3 * v3,
                -0.5 * d113 * v1 * v1 + h * s3 * v2 * v2)

    def energia(self, q, v):
        """Energía total (cinética + potencial, con la altura de la base como cero)."""
        q2, q3 = q[1], q[2]
        m11, m22, m23, m33 = self.inercia(q2, q3)
        cinetica = 0.5 * (m11 * v[0] ** 2 + m22 * v[1] ** 2 + 2 * m23 * v[1] * v[2] + m33 * v[2] ** 2)
        potencial = self.g * (self.s2t * math.sin(q2) + self.s3 * math.sin(q2 + q3))
        return cinetica + potencial

    # -- el camino rápido: aceleraciones dado el par ---------------------------------------------------------------
    def aceleraciones(self, q2, q3, v1, v2, v3, t1, t2, t3, bloq1=False, bloq2=False, bloq3=False):
        """q'' que producen los pares t1..t3. Una articulación bloqueada (fija o contra su tope) no acelera y
        las demás se resuelven con ella quieta."""
        c2, s2 = math.cos(q2), math.sin(q2)
        c3, s3 = math.cos(q3), math.sin(q3)
        c23, s23 = c2 * c3 - s2 * s3, s2 * c3 + c2 * s3
        a_, h, i3, g = self.a_, self.h, self.i3, self.g
        m11 = a_ * c2 * c2 + 2 * h * c2 * c23 + i3 * c23 * c23
        if m11 < INERCIA_MINIMA:
            m11 = INERCIA_MINIMA
        m22 = a_ + i3 + 2 * h * c3
        m23 = i3 + h * c3
        d112 = -2 * a_ * c2 * s2 - 2 * h * (s2 * c23 + c2 * s23) - 2 * i3 * c23 * s23
        d113 = -2 * h * c2 * s23 - 2 * i3 * c23 * s23
        r1 = t1 - (d112 * v1 * v2 + d113 * v1 * v3)
        r2 = t2 - (-0.5 * d112 * v1 * v1 - 2 * h * s3 * v2 * v3 - h * s3 * v3 * v3) - g * (self.s2t * c2 + self.s3 * c23)
        r3 = t3 - (-0.5 * d113 * v1 * v1 + h * s3 * v2 * v2) - g * self.s3 * c23
        a1 = 0.0 if bloq1 else r1 / m11
        if bloq2 and bloq3:
            return a1, 0.0, 0.0
        if bloq2:
            return a1, 0.0, r3 / i3
        if bloq3:
            return a1, r2 / m22, 0.0
        det = m22 * i3 - m23 * m23
        return a1, (r2 * i3 - m23 * r3) / det, (m22 * r3 - m23 * r2) / det

    def aceleraciones_con_topes(self, q, v, tau, fijas=(False, False, False), topes=True, vmax=None):
        """Como `aceleraciones`, pero una articulación contra su tope mecánico, o a su velocidad tope, que el par empuja
        hacia fuera queda quieta en aceleración (tope duro: no rebota ni sigue acelerando) y las demás se resuelven con ella así."""
        q1_, q2, q3 = q
        v1, v2, v3 = v
        b1, b2, b3 = fijas
        a = self.aceleraciones(q2, q3, v1, v2, v3, tau[0], tau[1], tau[2], b1, b2, b3)
        if not topes and vmax is None:
            return a
        lim = self.limites
        bloqueadas = [b1, b2, b3]
        for _ in range(3):      # BLOQUEAR UNA ARTICULACIÓN PUEDE CAMBIAR LA ACELERACIÓN DE LAS OTRAS: SE REVISA HASTA QUE NO CAMBIE
            cambio = False
            for i in range(3):
                if bloqueadas[i]:
                    continue
                afuera = False
                if topes:
                    lo, hi = lim[i]
                    afuera = (q[i] <= lo and v[i] <= 0.0 and a[i] < 0.0) or (q[i] >= hi and v[i] >= 0.0 and a[i] > 0.0)
                if not afuera and vmax is not None:
                    afuera = (v[i] >= vmax[i] and a[i] > 0.0) or (v[i] <= -vmax[i] and a[i] < 0.0)
                if afuera:
                    bloqueadas[i] = True
                    cambio = True
            if not cambio:
                break
            a = self.aceleraciones(q2, q3, v1, v2, v3, tau[0], tau[1], tau[2], *bloqueadas)
        return a


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% EL LAZO DEL MOTOR: UN SOLO LUGAR PARA SUS GANANCIAS Y SU ESTABILIDAD %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def ganancias_del_lazo(modelo, frecuencia_hz, amortiguamiento, tiempo_integral_s):
    """(kp, ki, kd) por articulación. El lazo se define por su frecuencia natural, IGUAL para todos los motores: con
    ω = 2π·f e I la inercia del brazo recto que ve cada articulación, Kp = ω²·I, Kd = 2·ζ·ω·I y Ki = Kp / tiempo integral.
    El par máximo del motor NO entra: solo recorta."""
    omega = 2.0 * math.pi * frecuencia_hz
    inercias = modelo.inercia_con_brazo_recto()
    kp = tuple(omega * omega * i for i in inercias)
    kd = tuple(2.0 * amortiguamiento * omega * i for i in inercias)
    ki = tuple(k / tiempo_integral_s for k in kp)
    return kp, ki, kd


def frecuencia_maxima(kp, kd, inercia):
    """Lo más rápido que oscila o se amortigua un lazo m·x'' + kd·x' + kp·x = 0: la raíz de mayor módulo (rad/s)."""
    return (kd + math.sqrt(kd * kd + 4.0 * kp * inercia)) / (2.0 * inercia)


def problemas_del_lazo(modelo, frecuencia_hz, amortiguamiento, tiempo_integral_s, paso_s):
    """None si el lazo se puede simular; si no, (campo, motivo) del primer problema. Lo usan el archivo del robot (al
    abrir) y la placa (al armarse): un hecho, un lugar."""
    datos = (frecuencia_hz, amortiguamiento, tiempo_integral_s, paso_s)
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in datos):
        return "simulacion", "la frecuencia del lazo, el amortiguamiento, el tiempo integral y el paso deben ser números finitos mayores que 0"
    omega = 2.0 * math.pi * frecuencia_hz
    # EL TÉRMINO INTEGRAL: Kd·Kp / (I·Ki) = 2·ζ·ω·Ti. DEBAJO DE 1 EL LAZO ES INESTABLE; SE EXIGE HOLGURA
    margen = 2.0 * amortiguamiento * omega * tiempo_integral_s
    if not margen >= MARGEN_INTEGRAL:
        minimo = MARGEN_INTEGRAL / (2.0 * amortiguamiento * omega)
        return ("tiempo_integral_s",
                f"con una frecuencia de {frecuencia_hz:g} Hz y un amortiguamiento de {amortiguamiento:g}, el término integral hace "
                f"inestable el lazo (margen {margen:.2g}, y hace falta al menos {MARGEN_INTEGRAL:g}): el tiempo integral debe "
                f"ser de al menos {minimo:.3g} s")
    kp, ki, kd = ganancias_del_lazo(modelo, frecuencia_hz, amortiguamiento, tiempo_integral_s)
    inercias = (modelo.inercia_con_brazo_recto()[0], modelo.a_ + modelo.i3 - 2 * modelo.h, modelo.i3)   # BASE, HOMBRO (PEOR), CODO
    for i, (a, b, c) in enumerate(zip(kp, kd, inercias)):
        rigidez = paso_s * frecuencia_maxima(a, b, c)
        if not rigidez <= UMBRAL_RIGIDEZ:
            return ("paso_ms",
                    f"el paso de cálculo de {paso_s * 1000:g} ms es demasiado grueso para un lazo de {frecuencia_hz:g} Hz en la "
                    f"articulación {i + 1} (paso × rapidez del lazo = {rigidez:.3g}, y el máximo es {UMBRAL_RIGIDEZ:g}): la "
                    "simulación se saldría de control. Reduce 'paso_ms' o 'frecuencia_lazo_hz'")
    return None


def comprobar_simulacion(robot):
    """Al abrir el archivo con motores elegidos: todo lo que haría tronar a la placa se rechaza aquí, con campo y motivo."""
    sim = robot.simulacion
    if sim.postura_inicial == "home" and robot.postura_home is None:
        raise ErrorConfiguracion("'simulacion.postura_inicial' es 'home', pero este robot no tiene postura de HOME (no trae "
                                 "'cinematica_inversa'): escribe los ángulos de servo.")
    for nombre, escenario in robot.masas.items():
        modelo = ModeloBrazo(robot, Masas.desde_escenario(escenario))
        problema = problemas_del_lazo(modelo, sim.frecuencia_lazo_hz.valor, sim.amortiguamiento.valor,
                                      sim.tiempo_integral_s.valor, sim.paso_ms / 1000.0)
        if problema is not None:
            campo, motivo = problema
            raise ErrorConfiguracion(f"En 'simulacion' ({campo}), con las masas de {nombre!r}: {motivo}.")


def angulos_del_modelo(robot, servos):
    """Ángulos de servo (grados) -> ángulos del modelo (radianes). Es servo_a_dh: un solo lugar decide el signo."""
    return tuple(math.radians(t) for t in servo_a_dh(robot, servos))


def servos_del_modelo(robot, q):
    """Inversa de angulos_del_modelo, SIN envolver: servo = offset + signo·theta (el brazo simulado nunca sale de su
    rango, así que no hay vuelta que envolver)."""
    return tuple(j.servo.offset + j.servo.signo * math.degrees(t) for t, j in zip(q, robot.articulaciones))


class SimuladorBrazo:
    """Integrador de paso fijo (RK4) del brazo.

    `fuerzas(q, v, z) -> (par, dz)` pone el par de los motores y la derivada de su estado interno `z` (la integral del
    error). Sin `fuerzas` el brazo está suelto. `fijas`: articulaciones que no se mueven (las comprobaciones del
    modelo las usan); `topes=False` apaga los topes mecánicos; `vmax`: tope duro de velocidad por articulación (rad/s).
    El reloj no entra aquí: el tiempo es solo la suma de los pasos.
    """

    def __init__(self, modelo, q0, v0=(0.0, 0.0, 0.0), z0=(), fijas=(False, False, False), topes=True,
                 vmax=None, fuerzas=None, paso=PASO_POR_OMISION):
        if not paso > 0 or not math.isfinite(paso):
            raise SimulacionInestable(f"El paso de cálculo debe ser un número mayor que 0 (llegó {paso!r}).")
        self.modelo = modelo
        self.q, self.v, self.z = tuple(map(float, q0)), tuple(map(float, v0)), tuple(map(float, z0))
        self.fijas, self.topes, self.vmax, self.fuerzas = tuple(fijas), topes, vmax, fuerzas
        self.paso = float(paso)
        self.t = 0.0
        self._cero = (0.0, 0.0, 0.0)
        if topes:  # LA POSTURA INICIAL TAMBIÉN TIENE QUE CABER EN LOS TOPES
            self.q = self._dentro(self.q)

    def _dentro(self, q):
        return tuple(min(max(x, lo), hi) for x, (lo, hi) in zip(q, self.modelo.limites))

    def _derivadas(self, q, v, z):
        if self.fuerzas is None:
            tau, dz = self._cero, ()
        else:
            tau, dz = self.fuerzas(q, v, z)
        # TOPE DURO DE VELOCIDAD: A TOPE Y EMPUJADO HACIA ADELANTE, ESA ARTICULACIÓN YA NO ACELERA Y LAS DEMÁS SE RESUELVEN CON ELLA QUIETA
        return self.modelo.aceleraciones_con_topes(q, v, tau, self.fijas, self.topes, self.vmax), dz

    def _topar(self, v):
        """Lleva la velocidad al tope duro (si lo hay), también en las etapas intermedias del RK4."""
        vmax = self.vmax
        return v if vmax is None else tuple(min(max(x, -m), m) for x, m in zip(v, vmax))

    def paso_rk4(self, h=None):
        """Avanza h segundos (por omisión, el paso del integrador) con un paso de Runge-Kutta de orden 4."""
        h = self.paso if h is None else h
        q, v, z = self.q, self.v, self.z
        a1, d1 = self._derivadas(q, v, z)
        q_b = tuple(x + 0.5 * h * y for x, y in zip(q, v))
        v_b = self._topar(tuple(x + 0.5 * h * y for x, y in zip(v, a1)))
        z_b = tuple(x + 0.5 * h * y for x, y in zip(z, d1))
        a2, d2 = self._derivadas(q_b, v_b, z_b)
        q_c = tuple(x + 0.5 * h * y for x, y in zip(q, v_b))
        v_c = self._topar(tuple(x + 0.5 * h * y for x, y in zip(v, a2)))
        z_c = tuple(x + 0.5 * h * y for x, y in zip(z, d2))
        a3, d3 = self._derivadas(q_c, v_c, z_c)
        q_d = tuple(x + h * y for x, y in zip(q, v_c))
        v_d = self._topar(tuple(x + h * y for x, y in zip(v, a3)))
        z_d = tuple(x + h * y for x, y in zip(z, d3))
        a4, d4 = self._derivadas(q_d, v_d, z_d)
        h6 = h / 6.0
        qn = tuple(x + h6 * (p + 2 * r + 2 * s + u) for x, p, r, s, u in zip(q, v, v_b, v_c, v_d))
        vn = tuple(x + h6 * (p + 2 * r + 2 * s + u) for x, p, r, s, u in zip(v, a1, a2, a3, a4))
        zn = tuple(x + h6 * (p + 2 * r + 2 * s + u) for x, p, r, s, u in zip(z, d1, d2, d3, d4))
        self._cerrar(qn, vn, zn)
        self.t += h

    def _cerrar(self, q, v, z):
        """Aplica topes y tope de velocidad al estado nuevo y comprueba que sea finito."""
        vmax = self.vmax
        if vmax is not None:
            v = tuple(min(max(x, -m), m) for x, m in zip(v, vmax))
        if self.topes:
            lim = self.modelo.limites
            q2, v2 = [], []
            for x, w, (lo, hi) in zip(q, v, lim):
                if x <= lo:
                    x, w = lo, max(w, 0.0)
                elif x >= hi:
                    x, w = hi, min(w, 0.0)
                q2.append(x)
                v2.append(w)
            q, v = tuple(q2), tuple(v2)
        for i, fija in enumerate(self.fijas):
            if fija:
                v = v[:i] + (0.0,) + v[i + 1:]
                q = q[:i] + (self.q[i],) + q[i + 1:]
        if not all(map(math.isfinite, q + v + z)):
            raise SimulacionInestable("La simulación produjo valores no finitos: se detiene sin entregar cifras. "
                                      "Revisa el paso de cálculo y los datos del motor.")
        self.q, self.v, self.z = q, v, z

    def avanzar(self, duracion):
        """Avanza `duracion` segundos con pasos fijos; el último puede ser más corto para llegar justo."""
        restante = float(duracion)
        n = int(restante // self.paso)
        for _ in range(n):
            self.paso_rk4()
        restante -= n * self.paso
        if restante > 1e-12:
            self.paso_rk4(restante)
        return self.t

    def energia(self):
        return self.modelo.energia(self.q, self.v)
