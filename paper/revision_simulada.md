# Revisión simulada del paper (evaluador de conferencia IEEE)

**Lectura no independiente.** Este informe lo escribió la misma conversación que ayudó a escribir el paper, así que el lector no es «fresco». Para que la revisión fuera independiente, habría que repetirla en una conversación nueva que solo reciba `main.pdf`. Este informe tampoco sustituye a un lector humano independiente, por ejemplo un profesor. Puede encontrar debilidades antes que un evaluador, pero no predice el resultado.

**Base de comparación.** La skill solo trae estadísticas de aceptación de la revista TMLR, y esto es una conferencia IEEE (AICCONF 2027). No tengo datos de AICCONF, así que no doy ninguna probabilidad de aceptación.

## Primera impresión (título, resumen, introducción, figuras, conclusiones, referencias)

1. **Pregunta y respuesta:** ¿puede una corrección residual aprendida mantener de pie las coreografías de un humanoide de servos baratos? Sí: en simulación, 90.9 % frente a 47.8 % del PD.
2. **Lo que choca enseguida:** el título dice «on a Low-Cost Hobby-Servo Humanoid», pero todo es simulación. El evaluador lo descubre recién en la sección VI.
3. **Lo que falta en las referencias:** el trabajo más cercano, los personajes robóticos que siguen animaciones hechas por artistas (Disney Research, RSS 2024). No se cita.
4. **Señal de alarma estadística:** valores p como 10⁻¹⁷⁴ hacen sospechar que se contaron como independientes los robots de una misma rutina.

## Comentarios mayores (cada uno con dónde está, qué afirma y cómo resolverlo)

**M1. Todo es simulación, pero el título y las contribuciones lo presentan como un robot real.** *(crítico)*
- Dónde: el título, el resumen y la primera contribución («runs on a Raspberry Pi»). La sección IV-D reconoce que no se ha medido en la Pi.
- Resolución: decir «in simulation» en el título o en la primera línea del resumen. Cambiar la contribución a «diseñada para correr en una Raspberry Pi; misma implementación en NumPy». No afirmar que «elimina» una fuente de diferencia sim-to-real; decir que la *reduce*.

**M2. El PD de comparación no se volvió a ajustar en el entorno actual.** *(crítico)*
- Dónde: secciones IV-E y V, y Tabla VI.
- El problema (lo vi en el repositorio; el evaluador no lo vería): `rl/pd.npy` es idéntico al del primer commit. Se ajustó antes de agregar los topes de las piernas, la colisión entre pies y el margen nuevo de la red. Además, su presupuesto de ajuste fue pequeño: 10 rondas × 12 candidatos × 3 robots.
- Un evaluador preguntará si el PD tuvo un trato justo.
- Resolución: volver a ajustar el PD en el entorno actual, con más presupuesto, y rehacer las tablas VI y X. Corre en CPU aquí mismo (`python rl/evaluate.py --tune`).

**M3. Los valores p tratan cada par (rutina, robot) como independiente.** *(crítico)*
- Dónde: resumen (p < 10⁻⁴⁵), Tabla VI, sección V-G.
- El problema: los 32 robots de una misma rutina no son independientes, así que los valores p salen inflados.
- Lo recalculé tomando la rutina como unidad (Wilcoxon e intervalo bootstrap del 95 %):
  - **Red frente a PD, entrenamiento:** +40.8 puntos, IC [31.5; 50.2], p = 1.1×10⁻⁷. Gana en 37 rutinas, empata en 9 y no pierde ninguna. **La conclusión se sostiene.**
  - **Red frente a PD, nunca vistas:** +46.3 puntos, IC [21.9; 70.3], p = 0.016. **Se sostiene.**
  - **Currículo frente a uniforme, nunca vistas:** +3.8 puntos, IC [0.0; 8.1], p = 0.25. **No es significativo.**
- Resolución: informar estos números en lugar de McNemar, o junto a él.

**M4. Las conclusiones dicen que el currículo «generaliza mejor», y no hay base para eso.** *(crítico)*
- Dónde: resumen, sección V-G y conclusiones («and the policy generalizes better to unseen choreographies»).
- Con la rutina como unidad no es significativo, y además es una sola semilla.
- Resolución: quitar esa frase. Lo que sí se sostiene es «iguala la media y sube las rutinas más débiles».

**M5. La referencia de la recompensa está mal descrita.** *(crítico: es un error de precisión técnica)*
- Dónde: secciones IV-B y IV-C, y el pie de la Tabla III. El texto dice que la referencia es «el movimiento de un robot ideal».
- Lo que hace el código (`env.py`, `_reference`): es una referencia *cinemática*. Toma la orientación, la altura y el reparto de carga que implica la pose si la suela de apoyo queda plana. No simula ningún robot.
- Resolución: reescribir esas frases. Así también se aclara por qué la referencia no contiene caídas.

**M6. «Lo que necesitan es una corrección que dependa del estado» es una afirmación causal que no está aislada.** *(mejora)*
- Dónde: final del resumen y sección V-H.
- El problema: la red también ve el futuro de la coreografía (preview), así que puede anticiparse. No se probó un ajuste abierto variable en el tiempo, ni un PD con esa anticipación.
- Resolución: suavizar a «ni las ganancias fijas ni un ajuste fijo bastan; la red, que combina realimentación y anticipación, sí». Otra opción es añadir ese experimento.

**M7. Falta el trabajo más cercano.** *(crítico para la novedad)*
- Dónde: Trabajo relacionado.
- Falta citar los personajes robóticos que siguen animaciones de artistas con RL (Grandia et al., «Design and control of a bipedal robotic character», RSS 2024, Disney Research), que es lo más parecido a «coreografías hechas a mano + RL». Lo cito de memoria: **verificar antes de citar**.
- Resolución: un párrafo de posicionamiento frente a ese trabajo. La diferencia está en el residual acotado, los servos de 9 g y un solo IMU.

**M8. La transferencia al robot real y la fidelidad al estilo no se miden.** *(mejora; ya está en Limitaciones)*
- La única métrica es «terminó de pie». Se puede añadir el error articular medio respecto a la coreografía con la red y con el PD (ya se mide la corrección media, unos 5°).

## Comentarios menores
- Resumen: tiene 241 palabras, cerca del límite de IEEE, y mezcla números de GPU (90.9 %) con números de CPU (33 % → 51 %). Hay que unificar la fuente o decir de dónde sale cada uno.
- «IMU mounted at an arbitrary orientation»: la orientación es conocida, con ±3° de error de montaje. Cambiar a «rotated».
- Referencia [21]: le falta el nombre de la conferencia.
- Tabla VIII: en [13] dice «proprioception», que está escrito de memoria; verificarlo o poner «—».
- Tabla X: con 32 robots por rutina, cada porcentaje tiene un intervalo de unos ±17 puntos. Conviene decirlo.
- Los porcentajes por rutina dependen del sorteo de robots (el video da otros valores). Conviene decirlo en el pie de la Fig. 5.

## Comprobé y quedaron descartados
- **Atravesar el suelo:** como solo chocan las suelas, una rutina baja podría completarse metiendo las rodillas en el suelo. Lo medí en 448 episodios (8 robots × 56 rutinas): en ninguno de los 406 que terminan de pie hay una parte que no sea suela más de 3 mm bajo el suelo.
- **Red frente a PD:** la ventaja se sostiene con la rutina como unidad (comentario M3).

## Criterios
- **¿Las afirmaciones están respaldadas por la evidencia?** Hoy, no del todo: fallan M1, M2, M4 y M5. Con M1 a M5 resueltos, sí.
- **¿Le interesa a la audiencia de la conferencia?** Sí: robótica educativa de bajo costo, RL residual y simulación masiva en GPU gratuita.

## Cambios pedidos
- **Críticos:** M1, M2, M3, M4, M5 y M7.
- **Mejoras:** M6 y M8, y los menores.

## Estado antes de enviar
- Tal como está, **no lo enviaría**: hay seis comentarios críticos abiertos.
- M1, M3, M4 y M5 son cambios de texto, de una hora de trabajo.
- M2 necesita volver a ajustar el PD en CPU, más o menos media hora, y rehacer dos tablas.
- M7 necesita buscar y verificar una referencia.
- Todo cabe antes del 20 de diciembre.
