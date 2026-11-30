"""Reporte del simulador del motor: python -m cosechador.simular --motor holgado,sin_par,lento --punto 500,300,1200

Planea un movimiento con el planeador de siempre, manda cada orden por la guardia de salida (con un reloj simulado, así
que el resultado no depende de la rapidez de la computadora) a la placa virtual con motor, y entrega UNA página HTML con,
por cada motor y por cada escenario de masas: lo ordenado contra lo simulado en el tiempo, el error máximo y final de la
punta en milímetros (contra la orden en escalones, que es contra lo que se dicta el veredicto, y, informativo, contra la
trayectoria que une las órdenes con rectas), el mayor escalón de la orden, qué motor llegó a su tope, si el brazo se asentó,
el veredicto contra el umbral de R1 y el origen más débil del que depende el resultado. Nivel 1: simulado (no hay placa ni
motor real detrás).

Si la simulación es inestable, dice por qué, sale con código 3 y NO escribe la página.
"""
import argparse
import base64
import html
import io
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cosechador.hardware.guardia import OrdenNegada
from cosechador.hardware.motor import guardia_con_motor, postura_inicial_de
from cosechador.movimiento import programa as programas
from cosechador.movimiento.invariantes import intervalo_ms
from cosechador.movimiento.trayectorias import plan_cosecha, plan_grabacion, plan_ir_y_volver, plan_puntos
from cosechador.robot import ErrorConfiguracion, cargar_robot
from cosechador.robot.cinematica import cinematica_directa, servo_a_dh
from cosechador.robot.config import ORIGENES, validar_forma_del_modelo
from cosechador.robot.dinamica import SimulacionInestable

LEYENDA = "nivel 1: simulado"
CODIGO_ARGUMENTOS, CODIGO_INESTABLE = 2, 3
NOMBRES_ARTICULACION = ("base", "hombro", "codo")


class ErrorDeUso(ValueError):
    """Lo que se pidió no se puede simular (punto fuera de alcance, programa que no abre, motor que no existe...)."""


class RelojSimulado:
    """La hora la mueve quien simula: la corrida no lee el reloj del sistema."""

    def __init__(self, t=0.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def esperar(self, segundos):
        self.t += segundos


@dataclass
class Corrida:
    """Una simulación: un juego de motores, un escenario de masas, un movimiento."""
    motores: tuple
    escenario: str
    t: np.ndarray                  # s desde la primera orden
    simulado: np.ndarray           # n x gdl, ángulos de servo
    ordenado: np.ndarray           # n x gdl, la última orden que había llegado a esa hora (enteros de la placa)
    error_mm: np.ndarray           # distancia entre la punta ordenada (en escalones) y la simulada
    error_max_mm: float
    error_final_mm: float
    umbral_mm: float
    topes: tuple                   # por articulación: (segundos en tope de par, segundos en tope de velocidad)
    topo: tuple                    # por articulación: (topó en par, topó en velocidad)
    origen_debil: tuple            # (origen, dato, nota)
    escalon_max_mm: float          # lo más que se movió la punta de una orden a la siguiente
    error_trayectoria_mm: np.ndarray   # INFORMATIVO: contra la trayectoria que une las órdenes con rectas en el tiempo
    error_trayectoria_max_mm: float
    error_trayectoria_final_mm: float
    asentado: bool                 # ¿al terminar la espera el brazo estaba quieto y ningún motor en su tope?
    motivo_no_asentado: str
    espera_s: float
    filas_tiradas: int             # filas de la traza que su tope obligó a tirar
    cuentas_de_origen: tuple       # ((origen, cuántos datos, grupos), ...) y el total
    total_de_datos: int
    ordenes: list = field(default_factory=list, repr=False)    # [(hora, enteros)] lo que recibió la placa
    emitidas: list = field(default_factory=list, repr=False)   # [servos] lo que la guardia dejó salir
    respuestas: list = field(default_factory=list, repr=False)

    @property
    def cumple(self):
        return self.error_max_mm <= self.umbral_mm


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% ORIGEN DE LOS DATOS %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def datos_de_la_corrida(robot, motores, escenario):
    """Todos los datos con origen de los que depende el resultado: [(nombre completo, Dato)]."""
    datos = [(f"masas.{escenario}.{n}", d) for n, d in robot.masas[escenario].datos()]
    vistos = []
    for nombre in motores:
        if nombre not in vistos:
            vistos.append(nombre)
            datos += [(f"motores.{nombre}.{n}", d) for n, d in robot.motores[nombre].datos()]
    datos += [(f"simulacion.{n}", d) for n, d in robot.simulacion.datos()]
    return datos


def origen_mas_debil(robot, motores, escenario):
    """(origen, dato, nota) del dato menos firme del que depende el resultado (supuesto < fuente < medido)."""
    datos = datos_de_la_corrida(robot, motores, escenario)
    nombre, dato = max(datos, key=lambda nd: ORIGENES.index(nd[1].origen))   # EL ÍNDICE MAYOR ES EL MÁS DÉBIL; EMPATA EL PRIMERO
    return dato.origen, nombre, dato.nota


def _grupo(nombre):
    """De qué parte del archivo es un dato: masas, un motor (su par, velocidad o retraso) o el lazo."""
    partes = nombre.split(".")
    if partes[0] == "masas":
        return "masas"
    if partes[0] == "motores":
        return f"motor {partes[1]}"
    return "lazo"


def cuentas_de_origen(robot, motores, escenario):
    """(((origen, cuántos, ((grupo, cuántos), ...)), ...), total): cuántos datos hay de cada origen, de más débil a más firme,
    y en qué grupos (masas, motor, lazo) están."""
    datos = datos_de_la_corrida(robot, motores, escenario)
    filas = []
    for origen in reversed(ORIGENES):
        grupos = {}
        for nombre, d in datos:
            if d.origen == origen:
                grupos[_grupo(nombre)] = grupos.get(_grupo(nombre), 0) + 1
        if grupos:
            filas.append((origen, sum(grupos.values()), tuple(grupos.items())))
    return tuple(filas), len(datos)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% LA CORRIDA %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

UMBRAL_QUIETO_GRADOS_S = 0.1     # POR ENCIMA DE ESTO, AL TERMINAR LA ESPERA, EL BRAZO «SIGUE MOVIÉNDOSE»


def _punta(robot, servos):
    return cinematica_directa(robot, servo_a_dh(robot, servos))


def simular(robot, plan, motores, escenario, paso_s=None, traza_maxima=None):
    """Corre `plan` (lista de Paso) contra la placa con motor y mide. Lanza OrdenNegada si la guardia lo niega y
    SimulacionInestable si el cálculo no es confiable (también si se vuelve inestable en medio de la corrida)."""
    reloj = RelojSimulado(0.0)
    extra = {} if traza_maxima is None else {"traza_maxima": traza_maxima}
    guardia, lectura = guardia_con_motor(robot, reloj, motores=motores, escenario=escenario, traza=True, paso_s=paso_s, **extra)
    inicio = postura_inicial_de(robot)
    emitidas, respuestas = [], []
    for paso in plan:
        if paso.servos is not None:
            try:
                _, contestado = guardia.enviar(*paso.servos)     # LA GUARDIA ES EL ÚNICO CAMINO A LA PLACA
            except OrdenNegada as negada:
                # LA GUARDIA CONVIERTE CUALQUIER FALLO DE LA PLACA EN UNA NEGATIVA: SI LA CAUSA FUE LA SIMULACIÓN, ES ESA
                if isinstance(negada.__cause__, SimulacionInestable):
                    raise negada.__cause__ from None
                raise
            emitidas.append(paso.servos)
            respuestas.extend(contestado)
        reloj.esperar(intervalo_ms(robot, paso) / 1000.0)
    if not emitidas:
        raise ErrorDeUso("El plan no trae ningún paso que mandar al robot.")
    reloj.esperar(robot.simulacion.asentamiento_s)
    lectura.avanzar_hasta(reloj())
    return _medir(robot, lectura, motores, escenario, inicio, emitidas, respuestas)


def _errores(robot, simulado, objetivo):
    """Distancia (mm) entre la punta de cada fila simulada y la de la fila de `objetivo`; guarda las puntas repetidas."""
    puntas, errores = {}, np.empty(len(simulado))
    for k, (o, s) in enumerate(zip(objetivo, simulado)):
        clave = tuple(o)
        if clave not in puntas:
            puntas[clave] = _punta(robot, clave)
        errores[k] = float(np.linalg.norm(_punta(robot, tuple(s)) - puntas[clave]))
    return errores


def _medir(robot, lectura, motores, escenario, inicio, emitidas, respuestas):
    filas = lectura.traza
    t_total = np.array([f[0] for f in filas])
    simulado = np.array([f[1] for f in filas])
    ordenes = lectura.ordenes
    orden_t = np.array([o[0] for o in ordenes])
    orden_v = np.array([o[1] for o in ordenes], dtype=float)
    t0 = orden_t[0]
    idx = np.searchsorted(orden_t, t_total, side="right") - 1
    ordenado = np.where((idx < 0)[:, None], np.array(inicio, dtype=float), orden_v[np.maximum(idx, 0)])
    errores = _errores(robot, simulado, ordenado)
    # EL MAYOR ESCALÓN: LO MÁS QUE SE MUEVE LA PUNTA ORDENADA DE UNA ORDEN A LA SIGUIENTE (LA PRIMERA, DESDE LA POSTURA INICIAL)
    puntas = [_punta(robot, tuple(inicio))] + [_punta(robot, tuple(v)) for v in orden_v]
    escalon = max(float(np.linalg.norm(b - a)) for a, b in zip(puntas, puntas[1:]))
    # INFORMATIVO: LA TRAYECTORIA QUE UNE LAS ÓRDENES CON RECTAS EN EL TIEMPO (LA POSTURA INICIAL, UN PASO ANTES DE LA PRIMERA)
    paso_s = robot.movimiento.ms_por_paso / 1000.0
    anclas_t = np.concatenate([[t0 - paso_s], orden_t])
    anclas_v = np.vstack([np.array(inicio, dtype=float), orden_v])
    trayectoria = np.column_stack([np.interp(t_total, anclas_t, anclas_v[:, j]) for j in range(anclas_v.shape[1])])
    err_tray = _errores(robot, simulado, trayectoria)
    # ¿SE ASENTÓ? AL TERMINAR LA ESPERA, QUIETO (MENOS DE 0.1°/s) Y NINGÚN MOTOR EN SU TOPE
    espera = robot.simulacion.asentamiento_s
    moviendose = [n for n, v in zip(NOMBRES_ARTICULACION, lectura.velocidades) if abs(v) > UMBRAL_QUIETO_GRADOS_S]
    en_tope = [f"{n} en su tope de {'par' if m == 'par' else 'velocidad'}" for n, m in zip(NOMBRES_ARTICULACION, lectura.en_tope) if m]
    motivos = ([f"sigue moviéndose: {', '.join(moviendose)}"] if moviendose else []) + (
        [f"sigue en su tope: {', '.join(en_tope)}"] if en_tope else [])
    cuentas, total = cuentas_de_origen(robot, motores, escenario)
    return Corrida(motores=tuple(motores), escenario=escenario, t=t_total - t0, simulado=simulado, ordenado=ordenado,
                   error_mm=errores, error_max_mm=float(errores.max()), error_final_mm=float(errores[-1]),
                   umbral_mm=robot.simulacion.umbral_punta_mm,
                   topes=tuple(zip(lectura.tiempo_tope_par, lectura.tiempo_tope_vel)), topo=lectura.topo(),
                   origen_debil=origen_mas_debil(robot, motores, escenario), escalon_max_mm=escalon,
                   error_trayectoria_mm=err_tray, error_trayectoria_max_mm=float(err_tray.max()),
                   error_trayectoria_final_mm=float(err_tray[-1]), asentado=not motivos, motivo_no_asentado="; ".join(motivos),
                   espera_s=espera, filas_tiradas=lectura.filas_tiradas, cuentas_de_origen=cuentas, total_de_datos=total,
                   ordenes=ordenes, emitidas=emitidas, respuestas=respuestas)


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% QUÉ SE SIMULA %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def plan_de_punto(robot, punto):
    plan = plan_ir_y_volver(robot, postura_inicial_de(robot), punto)
    if not any(p.servos is not None for p in plan):
        avisos = "; ".join(p.aviso for p in plan if p.aviso)
        raise ErrorDeUso(f"No se pudo planear el movimiento al punto {tuple(punto)}: {avisos}")
    return plan, f"ir al punto ({punto[0]:g}, {punto[1]:g}, {punto[2]:g}) mm y volver a HOME"


def plan_de_cosecha(robot):
    if not robot.puntos_demo:
        raise ErrorDeUso("El robot no trae 'puntos_demo_mm' para la cosecha de demostración.")
    plan, cosechados = plan_cosecha(robot, postura_inicial_de(robot), robot.puntos_demo)
    return plan, f"cosecha de demostración ({cosechados} de {len(robot.puntos_demo)} puntos alcanzados)"


def plan_de_programa(robot, ruta):
    try:
        prog = programas.cargar(ruta, robot)
    except programas.ErrorPrograma as e:
        raise ErrorDeUso(str(e)) from None
    if prog.tipo == "puntos":
        plan, problemas = plan_puntos(robot, postura_inicial_de(robot), prog)
    else:
        plan, problemas = plan_grabacion(robot, postura_inicial_de(robot), prog)
    if plan is None:
        raise ErrorDeUso("El programa no se puede recorrer: " + "; ".join(m for _, m in problemas))
    return plan, f"programa «{prog.nombre}» ({os.path.basename(ruta)})"


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% LA PÁGINA %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _figura(corrida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    colores = ("#1f6fb2", "#c0392b", "#2e8b57")
    for i, nombre in enumerate(NOMBRES_ARTICULACION):
        a.plot(corrida.t, corrida.ordenado[:, i], "--", color=colores[i], lw=1.0, alpha=0.8, label=f"{nombre}: ordenado")
        a.plot(corrida.t, corrida.simulado[:, i], "-", color=colores[i], lw=1.6, label=f"{nombre}: simulado")
    a.set_ylabel("ángulo de servo (grados)")
    a.legend(ncol=3, fontsize=7, loc="best")
    a.grid(alpha=0.3)
    b.plot(corrida.t, corrida.error_mm, color="#444444", lw=1.4, label="error de la punta")
    b.axhline(corrida.umbral_mm, color="#c0392b", ls=":", lw=1.2, label=f"umbral R1 ({corrida.umbral_mm:g} mm)")
    b.set_ylabel("error de la punta (mm)")
    b.set_xlabel("tiempo desde la primera orden (s)")
    b.legend(fontsize=7, loc="best")
    b.grid(alpha=0.3)
    fig.suptitle(f"{'/'.join(sorted(set(corrida.motores)))} · {corrida.escenario}", fontsize=10)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def _e(texto):
    return html.escape(str(texto))


def _tabla_de_datos(robot, nombres_motores, corridas):
    filas = []
    for escenario in dict.fromkeys(c.escenario for c in corridas):
        for n, d in robot.masas[escenario].datos():
            filas.append((f"masas.{escenario}.{n}", d))
    for m in nombres_motores:
        filas += [(f"motores.{m}.{n}", d) for n, d in robot.motores[m].datos()]
    filas += [(f"simulacion.{n}", d) for n, d in robot.simulacion.datos()]
    cuerpo = "".join(f"<tr><td>{_e(n)}</td><td>{d.valor:g}</td><td>{_e(d.origen)}</td><td>{_e(d.nota)}</td></tr>"
                     for n, d in filas)
    return ("<table><tr><th>Dato</th><th>Valor</th><th>Origen</th><th>Nota</th></tr>" + cuerpo + "</table>")


def _texto_topes(corrida):
    partes = []
    for nombre, (par_s, vel_s), (topo_par, topo_vel) in zip(NOMBRES_ARTICULACION, corrida.topes, corrida.topo):
        if topo_par:
            partes.append(f"{nombre}: topó en par ({par_s:.2f} s en el tope)")
        if topo_vel:
            partes.append(f"{nombre}: topó en velocidad ({vel_s:.2f} s en el tope)")
    return "; ".join(partes) if partes else "ningún motor topó (más de 0.1 s) en par ni en velocidad"


def _texto_origenes(c):
    origen, dato, nota = c.origen_debil
    cuentas = "; ".join(f"{o}: {n} de {c.total_de_datos} datos ({', '.join(f'{g} {k}' for g, k in grupos)})"
                        for o, n, grupos in c.cuentas_de_origen)
    return f"{origen} ({dato}{': ' + nota if nota else ''}). Por origen, {cuentas}"


def _error_final(c):
    """(etiqueta, texto): un error «final» solo si el brazo se asentó; si no, se llama como lo que es."""
    if c.asentado:
        return f"Error final de la punta (tras {c.espera_s:g} s de espera)", f"{c.error_final_mm:.1f} mm"
    return (f"Error al terminar la espera (no se asentó en {c.espera_s:g} s)",
            f"{c.error_final_mm:.1f} mm; no se asentó en {c.espera_s:g} s: {c.motivo_no_asentado}")


def _supuestos(robot, motores_usados):
    sim = robot.simulacion
    picos = [m for m in motores_usados if "pico" in robot.motores[m].par_max_nm.nota.lower()]
    return [
        "Las masas del brazo son supuestas, en tres escenarios; ninguna está medida.",
        "El error de la punta se mide contra la orden tal como sale: en escalones (cada orden vale hasta que llega la siguiente). "
        "Un escalón grande da un error grande aunque el motor lo siga bien; por eso cada corrida trae el mayor escalón y, solo "
        "como información, el error contra la trayectoria que une las órdenes con rectas. El veredicto es contra el escalón.",
        "El control interno del motor se modela como un lazo de posición genérico (par proporcional, integral y amortiguado) con "
        "tope de par y de velocidad. Su rigidez es un supuesto IGUAL para todos los motores: frecuencia "
        f"{sim.frecuencia_lazo_hz.valor:g} Hz, amortiguamiento {sim.amortiguamiento.valor:g}, tiempo integral "
        f"{sim.tiempo_integral_s.valor:g} s. El de un actuador real no se conoce: el tamaño del atraso es indicativo, no una predicción.",
        "El par del motor se toma constante con la velocidad; no se usa la curva real de par contra velocidad."
        + (f" La nota de {', '.join(picos)} dice que su par es de pico: aquí se usa como si fuera sostenido." if picos else ""),
        "Los topes mecánicos son ideales y aguantan cualquier carga; el tope de velocidad del motor frena sin costo.",
        "No entran fricción, holgura, flexión de los eslabones, resolución del sensor de posición ni la placa real.",
        "Parte de los datos de catálogo de motores está sin cotejar contra su fuente.",
    ]


def pagina(robot, descripcion, corridas):
    """El HTML completo, en una sola cadena y sin archivos aparte (las figuras van incrustadas)."""
    umbral = robot.simulacion.umbral_punta_mm
    juegos = list(dict.fromkeys(c.motores for c in corridas))
    nombres_motores = list(dict.fromkeys(m for j in juegos for m in j))
    resumen = "".join(
        f"<tr><td>{_e('/'.join(dict.fromkeys(c.motores)))}</td><td>{_e(c.escenario)}</td><td>{c.escalon_max_mm:.1f}</td>"
        f"<td>{c.error_max_mm:.1f}</td><td>{c.error_trayectoria_max_mm:.1f}</td>"
        f"<td>{c.error_final_mm:.1f}{'' if c.asentado else ' (no se asentó)'}</td><td class=\"{'bien' if c.cumple else 'mal'}\">"
        f"{'Cumple' if c.cumple else 'No cumple'}</td></tr>" for c in corridas)
    secciones = []
    for juego in juegos:
        secciones.append(f"<h2>Motor: {_e(' / '.join(juego) if len(set(juego)) > 1 else juego[0])}</h2>")
        for c in (c for c in corridas if c.motores == juego):
            etiqueta, valor = _error_final(c)
            tiradas = (f"<p class=\"mal\">La traza tiró {c.filas_tiradas} filas por su tope: las cifras de esta corrida se "
                       "midieron solo con las filas que quedaron.</p>") if c.filas_tiradas else ""
            secciones.append(
                f"<section><h3>Escenario de masas: {_e(c.escenario)}</h3>"
                f"<img alt=\"ordenado contra simulado\" src=\"data:image/png;base64,{_figura(c)}\">{tiradas}"
                "<table><tr><th>Medida</th><th>Resultado</th></tr>"
                f"<tr><td>Mayor escalón de la orden (lo que se mueve la punta ordenada de una orden a la siguiente)</td>"
                f"<td>{c.escalon_max_mm:.1f} mm</td></tr>"
                f"<tr><td>Error máximo de la punta (contra la orden en escalones)</td><td>{c.error_max_mm:.1f} mm</td></tr>"
                f"<tr><td>Error máximo contra la trayectoria que une las órdenes con rectas (solo informativo)</td>"
                f"<td>{c.error_trayectoria_max_mm:.1f} mm (al terminar: {c.error_trayectoria_final_mm:.1f} mm)</td></tr>"
                f"<tr><td>{_e(etiqueta)}</td><td>{_e(valor)}</td></tr>"
                f"<tr><td>Qué motor llegó a su tope</td><td>{_e(_texto_topes(c))}</td></tr>"
                f"<tr><td>Veredicto contra R1 ({umbral:g} mm)</td><td class=\"{'bien' if c.cumple else 'mal'}\">"
                f"{'Cumple' if c.cumple else 'No cumple'}: error máximo {c.error_max_mm:.1f} mm "
                f"{'no pasa' if c.cumple else 'pasa'} de {umbral:g} mm</td></tr>"
                f"<tr><td>Origen más débil del que depende</td><td>{_e(_texto_origenes(c))}</td></tr></table></section>")
    supuestos = "".join(f"<li>{_e(t)}</li>" for t in _supuestos(robot, nombres_motores))
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Simulador del motor, {_e(LEYENDA)}</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", sans-serif; max-width: 980px; margin: 24px auto; padding: 0 16px; color: #222; }}
h1 {{ font-size: 1.5em; }} h2 {{ margin-top: 2em; border-bottom: 2px solid #ccc; }} h3 {{ margin-bottom: 0.3em; }}
.leyenda {{ display: inline-block; background: #fff3cd; border: 1px solid #e0c36a; padding: 4px 10px; border-radius: 4px; font-weight: 600; }}
table {{ border-collapse: collapse; margin: 0.6em 0; font-size: 0.9em; }} td, th {{ border: 1px solid #ccc; padding: 4px 8px; text-align: left; }}
th {{ background: #f2f2f2; }} img {{ max-width: 100%; }} .bien {{ color: #1d6b3a; font-weight: 600; }} .mal {{ color: #a12622; font-weight: 600; }}
section {{ margin-bottom: 1.5em; }}
</style></head><body>
<h1>Simulador del motor: {_e(robot.nombre)}</h1>
<p><span class="leyenda">{_e(LEYENDA)}</span></p>
<p>Movimiento simulado: {_e(descripcion)}. Cada orden salió por la guardia de salida, con ángulos enteros, hacia una placa
virtual con motor; el brazo simulado se movió como lo permitieron el par, la velocidad y el retraso del motor. Esto no es una
medición: no hay placa ni motor real detrás.</p>
<h2>Resumen</h2>
<table><tr><th>Motor</th><th>Escenario de masas</th><th>Mayor escalón (mm)</th><th>Error máximo (mm)</th><th>Error máximo contra la trayectoria (mm)</th><th>Error al terminar (mm)</th><th>R1 ({umbral:g} mm)</th></tr>{resumen}</table>
<p>El veredicto compara el error máximo de la punta, entre lo ordenado en escalones y lo simulado, con el umbral de {umbral:g} mm.
Los tres escenarios de masa se corren siempre: ninguna masa está medida.</p>
{''.join(secciones)}
<h2>Supuestos y límites</h2>
<ul>{supuestos}</ul>
<h2>Datos usados y su origen</h2>
{_tabla_de_datos(robot, nombres_motores, corridas)}
</body></html>
"""


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% LÍNEA DE COMANDOS %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def _punto(texto):
    try:
        valores = tuple(float(x) for x in texto.split(","))
    except ValueError:
        valores = ()
    if len(valores) != 3 or not all(np.isfinite(valores)):
        raise argparse.ArgumentTypeError(f"El punto debe ser X,Y,Z en milímetros (llegó {texto!r}).")
    return valores


def generar(robot, nombres_motores, plan, descripcion):
    """Corre cada motor en cada escenario de masas y devuelve (corridas, html)."""
    corridas = []
    for nombre in nombres_motores:
        for escenario in robot.masas:
            corridas.append(simular(robot, plan, (nombre,) * robot.gdl, escenario))
    return corridas, pagina(robot, descripcion, corridas)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cosechador.simular", description="Simula un movimiento con un motor y "
                                 "entrega una página con lo ordenado contra lo simulado.")
    ap.add_argument("--robot", help="archivo YAML del robot (por omisión: ROBOT_CONFIG o robots/cosechador_3gdl.yaml)")
    ap.add_argument("--motor", required=True, help="nombre de motor, o varios separados por coma; cada uno se aplica a las "
                    "tres articulaciones y da una sección de la página")
    que = ap.add_mutually_exclusive_group(required=True)
    que.add_argument("--punto", type=_punto, help="X,Y,Z en mm: ir a ese punto y volver a HOME")
    que.add_argument("--cosecha", action="store_true", help="la cosecha de demostración (puntos_demo_mm del robot)")
    que.add_argument("--programa", help="ruta de un programa guardado (YAML)")
    ap.add_argument("--salida", default="simulacion.html", help="archivo HTML de salida (por omisión: simulacion.html)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return CODIGO_ARGUMENTOS if e.code else 0
    try:
        robot = cargar_robot(a.robot)
        nombres = [n.strip() for n in a.motor.split(",") if n.strip()]
        if not nombres:
            raise ErrorDeUso("--motor necesita al menos un nombre de motor.")
        for n in nombres:
            if n not in robot.motores:
                raise ErrorDeUso(f"No existe el motor {n!r}. Hay: {', '.join(robot.motores) or 'ninguno'}.")
        if not robot.masas:
            raise ErrorDeUso("El archivo del robot no trae la sección 'masas'.")
        validar_forma_del_modelo(robot)
        if a.punto is not None:
            plan, descripcion = plan_de_punto(robot, a.punto)
        elif a.cosecha:
            plan, descripcion = plan_de_cosecha(robot)
        else:
            plan, descripcion = plan_de_programa(robot, a.programa)
        _, contenido = generar(robot, nombres, plan, descripcion)
    except (ErrorConfiguracion, ErrorDeUso) as e:
        print(f"No se pudo simular: {e}", file=sys.stderr)
        return CODIGO_ARGUMENTOS
    except OrdenNegada as e:
        print(f"La guardia de salida negó una orden del movimiento y no se simula: {e.motivo}", file=sys.stderr)
        return CODIGO_ARGUMENTOS
    except SimulacionInestable as e:
        print(f"La simulación se detuvo porque es inestable y no se entregan cifras: {e}", file=sys.stderr)
        return CODIGO_INESTABLE
    Path(a.salida).write_text(contenido, encoding="utf-8")
    print(f"Página escrita en {a.salida} ({LEYENDA}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
