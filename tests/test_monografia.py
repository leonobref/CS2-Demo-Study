"""
Confere se os números citados na monografia batem com os arquivos de results/.

A monografia fica fora do repositório (../Monografia). Sem ela, ou sem os
resultados, os testes são pulados.

    python -m unittest tests.test_monografia
"""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
MONO = ROOT.parent / "Monografia"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@unittest.skipUnless(MONO.exists() and (ROOT / "results").exists(), "monografia ou resultados ausentes")
class NumerosDaMonografia(unittest.TestCase):
    def test_trechos_batem_com_os_resultados(self):
        from numeros_monografia import trechos
        cache, faltando = {}, []
        for arquivo, trecho in trechos():
            if arquivo not in cache:
                cache[arquivo] = norm((MONO / arquivo).read_text(encoding="utf-8"))
            if norm(trecho) not in cache[arquivo]:
                faltando.append(f"{arquivo}: {norm(trecho)[:120]}")
        self.assertEqual(faltando, [], "\n" + "\n".join(faltando))


if __name__ == "__main__":
    unittest.main()
