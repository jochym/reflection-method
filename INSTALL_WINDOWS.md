# Instrukcja instalacji i użycia na Windows

## 0. Instalacja Pythona (jeśli go nie masz)

Python i pip **nie są preinstalowane** w Windows — trzeba je zainstalować raz:

1. Wejdź na **[python.org/downloads/windows](https://www.python.org/downloads/windows/)**
2. Pobierz najnowszą wersję **Python 3.11+** (plik `.exe`, ok. 25 MB)
3. Uruchom instalator
4. ⚠️ **KRYTYCZNE: Zaznacz "Add Python to PATH"** (na dole pierwszego ekranu instalatora)
5. Kliknij "Install Now" → poczekaj na zakończenie
6. **Zamknij i otwórz nowy terminal** (PowerShell lub cmd)

Sprawdź:
```powershell
python --version
# Python 3.12.x

pip --version
# pip 24.x
```

> **Uwaga:** Jeśli `python` nie zadziała, spróbuj `py` (Python Launcher dla Windows).

---

## 1. Instalacja reflection-method

### Sposób A: Z GitHub (zalecany)

```powershell
# Wszystko razem (biblioteka + wykresy + CLI)
pip install "git+https://github.com/jochym/reflection-method.git[plot,cli]"

# Jeśli nawiasy kwadratowe dają problemy w PowerShell:
pip install git+https://github.com/jochym/reflection-method.git
pip install matplotlib click pyyaml
```

### Sposób B: Z kodu źródłowego (do rozwoju)

```powershell
git clone https://github.com/jochym/reflection-method.git
cd reflection-method
pip install -e ".[plot,cli]"
```

---

## 2. Sprawdzenie instalacji

```powershell
reflection-method --help
# lub
python -c "import reflection_method; print(reflection_method.__version__)"
```

Powinieneś zobaczyć pomoc CLI lub numer wersji (np. `0.3.1`).

---

## 3. Użycie CLI — przykład

Przygotuj plik danych w formacie AAVSO (plik `.txt` z nagłówkiem `#NAME,DATE-OBS,MAG,MAG_ERR,...`).

```powershell
# Uruchom na przykładowym pliku (dołączonym do repo po klonowaniu)
reflection-method tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt `
    -x DATE-OBS -y MAG -w MAG_ERR `
    -t iso -k 10 -d 3 -n 200 -b 60 -s 42 `
    -p v500_wykres.png
```

**Wyjaśnienie parametrów:**

| Parametr | Skrót | Domyślny | Opis |
|----------|-------|----------|------|
| `--x-col` | `-x` | `DATE-OBS` | Nazwa kolumny z czasem |
| `--y-col` | `-y` | `MAG` | Nazwa kolumny z magnitudą |
| `--w-col` | `-w` | (brak) | Nazwa kolumny z błędem (np. `MAG_ERR`) |
| `--time-format` | `-t` | `iso` | Format czasu: `iso` (data ISO → UTC) lub `jd` (Julian Date) |
| `--pts-per-knot` | `-k` | `10` | Punkty na węzeł spline |
| `--degree` | `-d` | `3` | Stopień spline (1–5) |
| `--n-scan` | `-n` | `200` | Rozdzielczość skanowania x₀ |
| `--n-bootstrap` | `-b` | `60` | Liczba iteracji bootstrap |
| `--seed` | `-s` | (brak) | Ziarno losowe dla powtarzalności |
| `--plot` | `-p` | (brak) | Zapisz wykres 4-panelowy do pliku |

**Wyjście (YAML domyślnie):**
```yaml
x0: 94.8619
x0_std: 0.1711
x0_lo: 94.7081
x0_hi: 95.0658
utc_time: '2026-08-08T22:14:03Z'
utc_uncertainty_s: 10.27
...
```

Dla skryptów: `--format json`.

---

## 4. Użycie w Pythonie (API)

```python
import numpy as np
from reflection_method import find_minimum

# x, y w dowolnych jednostkach czasu (JD, HJD, MJD, faza, minuty...)
x = np.array([...])  # czas
y = np.array([...])  # magnitudo (skala logarytmiczna)

# Ekleksja = maksimum krzywej magnitudo → find_peak=True
result = find_minimum(x, y, pts_per_knot=10, degree=3, n_bootstrap=60, find_peak=True)

print(f"Minimum w x0 = {result.x0:.4f} ± {result.x0_std:.4f}")
print(f"68% CI: [{result.x0_lo:.4f}, {result.x0_hi:.4f}]")
```

**Result (`MinimumResult`):**
- `x0` — moment minimum (te same jednostki co `x`)
- `x0_std` — odchylenie standardowe z bootstrap
- `x0_lo`, `x0_hi` — granice 68% przedziału ufności
- `sigma_min` — minimalne σ₂
- `n_points`, `n_bootstrap` — liczba punktów i iteracji

---

## 5. Gdzie znaleźć pliki testowe

Po `git clone https://github.com/jochym/reflection-method.git`:

```
tests/fixtures/V456_Cyg_2461251_2026-07-29_G.aavso.txt
tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt

examples/quickstart.py          # minimalny skrypt
examples/plot_aavso.py          # pełny przykład z wykresami
examples/notebook/example.ipynb # Jupyter Notebook
```

Uruchomienie przykładu z wykresami:
```powershell
pip install "git+https://github.com/jochym/reflection-method.git[plot]"
python examples/plot_aavso.py
# Wykresy trafią do examples/plots/
```

---

## 6. Typowe problemy i rozwiązania

| Problem | Rozwiązanie |
|---------|-------------|
| `'pip' is not recognized` | Zainstaluj Python z **"Add Python to PATH"** lub używaj `python -m pip ...` |
| Błąd przy `[plot,cli]` w PowerShell | Zainstaluj bez nawiasów: `pip install git+...` potem `pip install matplotlib click pyyaml` |
| `reflection-method` nie znalezione po instalacji | **Zamknij i otwórz nowy terminal** (odświeża PATH) |
| `ModuleNotFoundError: numpy` / `scipy` | `pip install numpy scipy` (mają gotowe wheels na Windows) |
| Polskie znaki / UTF-8 w terminalu | W PowerShell: `chcp 65001` |
| Błąd kompilacji (raro) | Zainstaluj [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) — ale numpy/scipy/matplotlib mają wheels, więc zazwyczaj niepotrzebne |

---

## 7. Wymagania systemowe

- **Windows 10/11** (64-bit)
- **Python 3.10+** (zalecane 3.11+)
- **RAM**: min. 2 GB (dla bootstrap 60+ iteracji na dużych zbiorach więcej)
- **Miejsce na dysku**: ok. 200–500 MB (numpy, scipy, matplotlib)

---

## 8. Licencja

GPL-3.0-or-later — zobacz [LICENSE](LICENSE).

---

## 9. Linki pomocnicze

- **Repozytorium:** https://github.com/jochym/reflection-method
- **Issues (błędy/pytania):** https://github.com/jochym/reflection-method/issues
- **Dokumentacja API:** [docs/API.md](docs/API.md)
- **Szczegóły techniczne:** [docs/TECHNICAL.md](docs/TECHNICAL.md)