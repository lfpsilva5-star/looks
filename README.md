# Meu Cabide

Guarda-roupa digital com estilista de IA. É uma página única (`app/index.html`), sem etapa de build, publicada como artefato privado do Claude.

- **Vestir**: descreve a ocasião e o tempo; a IA monta até três looks só com peças do armário. Dá para fixar peças, trocar, pedir outra direção, salvar e registrar o uso.
- **Armário**: fotos da câmera ou da galeria. A IA identifica e separa as peças; o fundo liso é removido no próprio navegador.
- **Looks**: combinações salvas ou montadas à mão.
- **Mala**: lista de viagem com looks por dia.

## Recursos do artefato

`{"db":{"rules":[{"path":"","read":"admin","write":"admin"}]},"assets":{},"sample":{"images":true},"ui":{"claims":"all"}}`

`db` guarda `pecas`, `looks`, `malas` e `perfil/eu`; `assets` guarda as fotos; `sample` chama o Claude com a conta de quem usa. Fora do Claude, a página abre sem IA e sem gravação.
