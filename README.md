# Meu Cabide

Guarda-roupa digital com estilista de IA. A página é `app/index.html`, com o tratamento de fotos em `app/estudio.js`; não há etapa de build. É publicada como artefato privado do Claude.

- **Vestir**: descreve a ocasião e o tempo; a IA monta até três looks só com peças do armário. Dá para fixar peças, trocar, pedir outra direção, salvar e registrar o uso.
- **Armário**: fotos da câmera ou da galeria. A IA identifica e separa as peças; o estúdio deixa a foto com cara de loja.
- **Looks**: combinações salvas ou montadas à mão.
- **Mala**: lista de viagem com looks por dia.

## Estúdio de fotos

Roda inteiro no aparelho: recorta com `modelo/u2netp.onnx` (U²-Net leve, Apache 2.0) via ONNX Runtime Web 1.20.1 (`modelo/ort.wasm`, MIT), refina o contorno pela cor, atenua amassados por suavização que preserva bordas, uniformiza a luz e centraliza a peça. A foto original fica guardada (`foto`); a tratada fica em `rec`. `v: 2` marca peças que já passaram pelo estúdio e `ferro` guarda a intensidade (0 a 2). Sem o modelo, vale o recorte simples de fundo liso.

## Recursos do artefato

`{"db":{"rules":[{"path":"","read":"admin","write":"admin"}]},"assets":{},"sample":{"images":true},"ui":{"claims":"all"}}`

`db` guarda `pecas`, `looks`, `malas` e `perfil/eu`; `assets` guarda as fotos; `sample` chama o Claude com a conta de quem usa. Fora do Claude, a página abre sem IA e sem gravação.
