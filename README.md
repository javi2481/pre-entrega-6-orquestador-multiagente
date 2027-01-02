# PE6 · Orquestador multiagente de análisis comercial

**Rodolfo Javier Berrone · AI Engineering · Python 3.12**

En la [PE5](https://github.com/javi2481/pre-entrega-5-agente-langgraph) un agente resolvía la consulta completa. Acá separé la búsqueda de pedidos del cálculo de indicadores. El supervisor puede pedir más información antes de cerrar el informe.

**Probalo con esta pregunta:** ¿Cuál fue el producto más caro del último pedido de Ana López y cuánto promedió por pedido?

El primer resumen trae importes por pedido. Para responder qué producto costó más, el investigador vuelve a SQLite y busca los artículos del pedido 1003. El resultado es un teclado mecánico de **$5.500** y un promedio de **$4.833,33** entre tres pedidos.

[Ver la demo ejecutada](notebooks/demo.ipynb) · [Comprobar la memoria en dos procesos](traces/dos_procesos.txt) · [La misma prueba con OpenAI](traces/dos_procesos_openai.txt) · [Decisiones de las entregas anteriores](docs/recorrido.md)

## Probar en cinco minutos

Desde la raíz del proyecto, con Python 3.12 instalado:

```bash
python -m venv .venv
# Linux o macOS
source .venv/bin/activate
# En Windows PowerShell usá .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python main.py "Informe de Ana López" --thread ana --modo local
python main.py "¿Y el producto más caro del último pedido?" --thread ana --modo local
python -m pytest -q
```

El primer arranque crea una tienda de ejemplo en `data/tienda.db`. La memoria queda en `checkpoints.db`. Para ejecutar el notebook en VS Code o Jupyter, elegí el intérprete del entorno y ejecutá las celdas en orden. Las salidas de las secciones 1 a 6 corresponden al modo local y las de la sección 7, a una corrida con `gpt-4o-mini`.

### Dos formas de tomar decisiones

- **Con LLM.** Copiá `.env.example` a `.env`. Elegí `LLM_PROVIDER=openai` y completá `OPENAI_MODEL` y `OPENAI_API_KEY`, o usá `anthropic` y las dos variables equivalentes. Elegí un modelo con salida estructurada. Ejecutá `python main.py "Informe del cliente 102" --modo openai`. El notebook ya incluye una corrida guardada con `gpt-4o-mini` (sección 7), donde se ve al supervisor decidiendo y justificando cada elección. El supervisor elige entre las rutas permitidas y justifica su elección. Antes de llamar al modelo, el investigador descarta con palabras clave lo que está fuera de alcance (ver [Quién decide el alcance](#quién-decide-el-alcance)). Después extrae la consulta con salida estructurada y usa *tool calling* nativo: el modelo recibe `buscar_cliente` y `buscar_pedidos` con `bind_tools` y decide cuáles llamar, con qué argumentos y en qué orden. Con un ID va directo a `buscar_pedidos`; con un nombre, primero busca al cliente. El código revisa la traza de herramientas y solo acepta los pedidos de un cliente respaldado: su ID figura en la pregunta, viene de la pregunta anterior o salió de `buscar_cliente` como único resultado para un nombre que escribió el usuario. Si el cliente es ambiguo, el ID no existe o el nombre y el ID no coinciden, el mensaje lo arma el código, y las cifras siempre salen del JSON de SQLite. El bucle corta a los cuatro turnos. Ver [traces/herramientas_openai.txt](traces/herramientas_openai.txt). El analista solicita el detalle o el resumen. Cada rol recibe su propio prompt y solo los datos que necesita. Se probó con `gpt-4o-mini`, que alcanza para estas decisiones. Se reintenta una vez ante errores transitorios o de formato. Las llamadas externas pueden generar costos.
- **Local, por defecto.** Reglas explícitas sustituyen las decisiones del modelo. Se ejecutan el mismo StateGraph, el acceso a SQLite, las herramientas, la memoria y las validaciones. Este modo permite reproducir las pruebas sin credenciales. Reconoce nombres del ejemplo, ID de cliente y algunas continuaciones. El alcance es un cliente por consulta, resumen de pedidos y producto más caro del último pedido válido. No interpreta comparaciones arbitrarias ni períodos.

## Cómo se delega

```mermaid
flowchart TD
    U([Consulta]) --> S{Supervisor}
    S -->|Buscar o ampliar| I[Investigador]
    I -->|Pedidos y artículos| S
    S -->|Calcular o corregir| A[Analista]
    A -->|Métricas o dato faltante| S
    S -->|Comprobar| V[Validación]
    V -->|Aprobación o motivo| S
    S -->|Validado o aclaración| F[Síntesis]
    F --> E([Fin])
```

Elegí la jerarquía porque el cálculo depende de los pedidos recuperados y necesito un punto de control antes de responder. Cada especialista devuelve solo su parte del estado. El supervisor usa `with_structured_output(Decision)`, que devuelve la ruta y una frase que la justifica, y la función de enrutamiento devuelve un `Literal`. En cada paso el código calcula las rutas permitidas y solo consulta al modelo cuando hay más de una. El modelo decide en tres momentos. Al inicio, si la pregunta trata sobre la tienda o hay que aclarar sin consultar la base. Antes de calcular, puede pedir ya el detalle de artículos al investigador o dejar que el analista lo pida. En los pasos intermedios no se le ofrece `aclarar`: en una prueba con `gpt-4o-mini` cortaba informes válidos porque todavía no había métricas. El supervisor también le indica al modelo la `etapa` (inicio, cálculo o cierre), y el prompt separa las reglas por etapa. Sin ese campo, el modelo aplicaba al inicio la regla del cierre. Medido con 10 decisiones iniciales por pregunta, eligió `aclarar` en 7 de 40 preguntas válidas; con `etapa`, en 0 de 40. Las 20 preguntas ajenas a la tienda se aclararon siempre. La medición se repite con `python evals/medir_supervisor.py`, que hace unas 60 llamadas cortas al modelo. Calcular, validar y las correcciones de la validación los fija el código. Después de validar, elige entre finalizar, aclarar o pedir ese detalle si el extractor no lo detectó. Con `aclarar` el informe validado se muestra igual, así que un error del modelo no pierde datos. Una ruta fuera del conjunto permitido se descarta. Nunca se publican importes sin validación.

| Responsabilidad | Código | Cómo comprobarla |
|---|---|---|
| Estado y contratos Pydantic | [state.py](state.py) | Los campos de investigación y análisis se guardan separados. `contribuciones` registra qué agente intervino en cada paso y qué aportó. |
| Enrutamiento dinámico | [graph.py](graph.py) y [supervisor.py](supervisor.py) | La segunda consulta de la demo necesita una segunda búsqueda. |
| Investigación | [research_agent.py](agents/research_agent.py) y [tools](tools/research.py) | El nombre se traduce a un ID y luego se buscan pedidos y detalle. |
| Análisis | [analyst_agent.py](agents/analyst_agent.py) y [cálculos](tools/analysis.py) | La media usa pedidos válidos. La participación usa el último válido sobre el total. |
| Validación y síntesis | [validation.py](validation.py) | Se comparan IDs, importes, porcentajes y detalle del pedido. |
| Pruebas | [test_orquestador.py](tests/test_orquestador.py) | Incluyen error intencional del analista, corte de ciclo, ambigüedad y reinicio. |

### Quién decide el alcance

El informe cubre todo el historial de un cliente. Los períodos, las comparaciones, los rankings y los pedidos puntuales quedan afuera. Lo decide el código con palabras clave, con y sin LLM.

Antes lo decidía el modelo. El 28 de diciembre de 2026, con `gpt-4o-mini` y el commit `982c452`, "¿Cuánto pidió Lucía Fernández?" se rechazó 8 de 10 veces: 7 como un pedido puntual y 1 como un período. Es una pregunta válida, y la respuesta correcta es que no tiene pedidos válidos. En la PE7, que tenía el mismo problema, aclarar el prompt no alcanzó: siguió fallando 7 de 10 veces.

Con el alcance en el código, la misma pregunta y el mismo modelo dieron 0 rechazos en 10 corridas, todas con la respuesta correcta. En 1 de las 10 el supervisor antepuso un aviso innecesario ("El informe no incluye detalles sobre los pedidos específicos de Lucía Fernández") al informe correcto. Es una sola pregunta: no mide el resto de las consultas.

"Hoy", "días" y "desde" cuentan como período, salvo en frases que no piden uno: "Informe de Ana López al día de hoy" se responde y "¿Cuánto gastó Ana López hoy?" se rechaza.

**Límite conocido.** Las palabras clave no reconocen todas las formas de pedir algo fuera de alcance. "¿Cuánto gastó Ana López este verano?" o "¿Qué compró Ana López en la orden 1002?" pasan el filtro, y el informe trae el total de todo el historial. Con LLM, el supervisor puede advertirlo al cierre, pero no está garantizado. En modo local no hay aviso.

### Cómo se resuelven los conflictos

Si el analista incluye un pedido cancelado, la validación pide recalcular. Si falta el detalle, el supervisor devuelve la tarea al investigador. Si hubo dos coincidencias de apellido, se pide aclaración y se puede responder con el nombre completo. Si el error persiste, el sistema corta después de nueve decisiones. El límite global de 32 pasos queda como segunda protección.

Si una herramienta o el modelo fallan y los reintentos no alcanzan, el grafo no se corta. Cada nodo está envuelto en `con_registro` ([graph.py](graph.py)), que captura la excepción y devuelve un mensaje claro: no se pudo leer la base de datos, el modelo no respondió o hubo un error inesperado. El detalle técnico no llega al usuario: queda en el `motivo` de la traza. Un especialista que falla vuelve al supervisor con una aclaración, y el supervisor la envía a la síntesis. Si falla la síntesis, la respuesta se arma en el mismo nodo.

Los datos de la tienda son ficticios. El total suma pedidos no cancelados, incluidos pendientes y en camino. Es el importe pedido, no una prueba de pago. En cada turno se reinician los resultados y los mensajes intermedios. Solo se conserva el último ID identificado con éxito. Las herramientas se invocan dentro de los especialistas para evitar que queden llamadas sin respuesta en el siguiente turno.

## Qué se comprobó

| Caso | Resultado esperado |
|---|---|
| Ana López | 3 pedidos, $14.500 y 48,28 % en el último |
| Carlos García | $140.000, con el 1008 cancelado fuera del cálculo |
| García | Pide elegir entre Carlos y Marta |
| Lucía Fernández | Sin promedio ni porcentaje |
| Cliente 999 | Explica que el cliente no existe |

El notebook registra eventos observables de cada nodo. La prueba de persistencia arranca dos procesos distintos. Las secciones 1 a 6 del notebook y `traces/dos_procesos.txt` se obtuvieron en modo local. La sección 7 del notebook es una corrida real con `gpt-4o-mini`. `traces/dos_procesos_openai.txt` es una corrida real con `gpt-4o-mini` en dos procesos separados, con el mismo hilo. En ella el supervisor explica cada decisión del modelo. Por ejemplo, pide el detalle de artículos antes de calcular y cierra cuando el informe ya incluye lo preguntado. Es una corrida por escenario, no una medición estadística.

## Verificación manual con OpenAI en GitHub

El propietario puede abrir [Actions → Verificar con OpenAI](https://github.com/javi2481/pre-entrega-6-orquestador-multiagente/actions/workflows/openai.yml) y ejecutar **Run workflow** sobre `main`. La prueba realiza una consulta de ejemplo y comprueba el total y el promedio del cliente ficticio 102. Una consulta puede generar varias llamadas facturables al modelo.

La clave se configura en **Settings → Secrets and variables → Actions → New repository secret** con el nombre `OPENAI_API_KEY`. El modelo predeterminado es `gpt-4o-mini` y se puede cambiar con la variable de repositorio `OPENAI_MODEL`. Solo el paso manual de prueba recibe la clave. Los tests de cada push y pull request funcionan sin ella. Para una copia local se usa el archivo privado `.env`.
