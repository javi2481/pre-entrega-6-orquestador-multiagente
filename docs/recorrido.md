# De la conexión al modelo a la API

Cada entrega se puede clonar de forma independiente. Esta es la relación entre las decisiones del proyecto y el trabajo anterior.

| Entrega | Proyecto | Qué conservé o aprendí |
|---|---|---|
| PE1 | [Cliente asíncrono](https://github.com/javi2481/pre-entrega-1-cliente-llm-asincrono) | Proveedor configurable, llamadas asíncronas y tiempo de espera. |
| PE2 | [Entidades técnicas](https://github.com/javi2481/pre-entrega-2-extraccion-entidades) | Validar las respuestas con Pydantic y reintentar solo fallos recuperables. |
| PE3 | [RAG local](https://github.com/javi2481/pre-entrega-3-rag-local) | Vincular la respuesta a la fuente y pedir aclaración si faltan datos. |
| PE4 | [Búsqueda híbrida](https://github.com/javi2481/pre-entrega-4-rag-pinecone) | Evaluar con consultas cuyo resultado se conoce de antemano. |
| PE5 | [Agente ReAct](https://github.com/javi2481/pre-entrega-5-agente-langgraph/tree/7bf057ef6c6e5623019d5ff0da205b0af7921194) | Adapté el generador de datos, las tres herramientas de lectura y la configuración del modelo. Separé la memoria del dominio. |
| PE6 | Orquestador | El investigador recupera pedidos, el analista calcula y el supervisor revisa. |
| PE7 | API | El mismo constructor de grafo acepta un almacenamiento de checkpoints y un nodo de aprobación. |

## Por qué SQLite

Los importes, las fechas y el estado de los pedidos ya están estructurados. Para sumar por cliente necesito las filas exactas, incluidas las cancelaciones. Una búsqueda por similitud podría dejar afuera un pedido. La parte reutilizable de las PE3 y PE4 es cómo verificar el origen y medir los resultados. Para este caso no hace falta desplegar una base vectorial.

## Cómo explicarlo con un caso

En el pedido 1003 la tienda informa $7.000. El investigador devuelve los artículos solo cuando se le pide el detalle. El teclado cuesta $5.500 y el soporte $1.500. La validación controla que la suma coincida con el importe original. Si difiere, vuelve a pedir el detalle antes de cerrar.
