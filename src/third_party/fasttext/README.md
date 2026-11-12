# Prediction-only fastText

The C++ prediction sources are from `fasttext-predict` 0.9.2.4, the exact
package used by the board's `fast-langdetect` 0.2.5. The archive URL and SHA-256
are recorded in `provenance.json`. Source changes are limited to whitespace
normalization. The upstream MIT license is retained in `LICENSE`.

`lid.176.ftz` is the unmodified fastText language identification model bundled
with the reference fast-langdetect package. SHA-256:
`8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`.
It is embedded at build time so the C++ runtime does not depend on Python or
network access. Model: https://fasttext.cc/docs/en/language-identification.html

The model is distributed under CC BY-SA 3.0:
https://creativecommons.org/licenses/by-sa/3.0/ . It was trained on Wikipedia,
Tatoeba and SETimes by the fastText authors. Cite:
Armand Joulin, Edouard Grave, Piotr Bojanowski, Matthijs Douze, Herve Jegou,
Tomas Mikolov. *FastText.zip: Compressing text classification models.* 2016.

The language wrapper also reproduces fast-langdetect's Japanese-to-Chinese
mapping when the input contains no kana. The model remains unmodified.
