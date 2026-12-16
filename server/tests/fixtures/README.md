# Regression fixtures

`reference/` preserves the inputs and expected results of the nine CPU
differential tests from Lexis at `25a4a17`, a revision kept in the private
development history. The loader checks the source
revision and the SHA-256 of each serialized request before using the
recorded reference output. The Rust suite runs without an interpreter.
The frozen regeneration script (`tools/generate.py`)
and its original Python 3.12 and Rust comparison tests live in the private
research repository. Compare regenerated files byte for byte before
accepting any changes to the expected results.

`terms_fr.json` and `cohere_fr.json` are the unmodified synthetic resources
from the December 12 terms and December 14 GGUF experiments. The GPU tests
use them with separately provisioned model weights and replay inputs.
