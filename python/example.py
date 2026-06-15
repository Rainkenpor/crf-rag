"""Ejemplo mínimo de uso de CRF-RAG."""
from crf_rag import CRFConfig, CRFRetriever

documento = """
El señor y la señora Dursley, que vivían en el número 4 de Privet Drive,
estaban orgullosos de decir que eran muy normales. El señor Dursley era
director de Grunnings, una empresa que fabricaba taladros.
Harry Potter fue aceptado en el colegio Hogwarts de magia y hechicería.
La Piedra Filosofal estaba protegida por Fluffy, un perro de tres cabezas.
"""

retriever = CRFRetriever("jinaai/jina-embeddings-v2-base-es", CRFConfig(unit="chunk", target=320))
retriever.build_index(documento)

pasajes = retriever.query("¿Qué animal custodia la Piedra Filosofal?", top_k=3)
print("Top pasajes:")
for i, p in enumerate(pasajes, 1):
    print(f"  {i}. {p.strip()[:120]}...")
