/** Ejemplo mínimo de uso de CRF-RAG. */
import { CRFRetriever } from './src/crf';

async function main() {
  const documento = `
    El señor y la señora Dursley, que vivían en el número 4 de Privet Drive,
    estaban orgullosos de decir que eran muy normales. El señor Dursley era
    director de Grunnings, una empresa que fabricaba taladros.
    Harry Potter fue aceptado en el colegio Hogwarts de magia y hechicería.
    La Piedra Filosofal estaba protegida por Fluffy, un perro de tres cabezas.
  `;

  const retriever = new CRFRetriever('jinaai/jina-embeddings-v2-base-es', {
    unit: 'chunk',
    target: 320,
  });

  await retriever.buildIndex(documento);

  const pasajes = await retriever.query('¿Qué animal custodia la Piedra Filosofal?', 3);
  console.log('Top pasajes:');
  pasajes.forEach((p, i) => console.log(`  ${i + 1}. ${p.trim().slice(0, 120)}...`));
}

main().catch(console.error);
