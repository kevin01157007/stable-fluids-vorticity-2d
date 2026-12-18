
| 組員1 | 組員2 |
| --- | --- |
| 邱顯成 | 洪翊豪 |

### 1. 檔案架構拆分

建議將原本單一的 `main.py` 拆成三個主要檔案（外加一個延伸模組）：
- **`cpu_baseline.py`（組員 1 維護）：** 直接複製你原本的 `main.py`，拿掉 `matplotlib` 存檔動畫的程式碼，改成純計算迴圈用來測量 $48 \times 48$ 與 $256 \times 256$ 下的 CPU FPS 基準。
    
- **`solver.py`（組員 1 負責）：** 將原本所有的物理函式封裝成一個 `@ti.data_oriented` 的 `FluidSolver` 類別，負責管理所有 Taichi GPU 場變數與偏微分方程求解。
    
- **`main.py`（組員 2 負責）：** 取代原本的 `run_sim()`，負責建立 `ti.ui.Window`、讀取滑鼠與 UI slider 狀態、呼叫 `solver.step()`，並將 `density` 轉換為 RGB 畫面輸出。
    
- **`boids.py`（組員 2 延伸項目）：** 獨立的魚群類別，負責 `Boids` 粒子更新，並透過讀寫 `solver` 的速度場與外力場達成 `two-way coupling`。
    
### 2. 程式碼函式重構對照表

| **原 main.py 區塊**                                    | **歸屬檔案**                            | **改寫重點**                                                                                                                            |
| --------------------------------------------------- | ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `p`, `speed`, `density`（2D list）                    | `solver.py`（組員 1）                   | 改為 `ti.field` 與 `ti.Vector.field`；為避免 GPU平行運算讀寫衝突，速度與密度需建立雙緩衝（`ping-pong buffer`，如 `u` 與 `u_new`）。                                  |
| `boundary_scalar`, `boundary_speed`                 | `solver.py`（組員 1）                   | 改寫為 `@ti.func`，供 diffusion、advection 與 projection 的 kernel 內部呼叫。                                                                    |
| `diffuse_speed`, `diffuse_density`                  | `solver.py`（組員 1）                   | 原程式在迴圈內原地讀寫 `new_speed`（`Gauss-Seidel` 法），在 GPU 上會產生 `race condition`，需改為雙緩衝或 `Red-Black Jacobi iteration`。                         |
| `advect_speed`, `advect_density`                    | `solver.py`（組員 1）                   | 數學邏輯與 `bilinear interpolation` 完全沿用，僅需將雙層 `for` 迴圈改為 `@ti.kernel`。                                                                  |
| `poisson_correction`, `new_jacobbi_iter`, `project` | `solver.py`（組員 1）                   | 拆為三個獨立 `@ti.kernel`：`compute_divergence`、`jacobi_pressure`（建議改用雙緩衝取代原本每輪複製 list 的寫法）、`subtract_gradient`。                           |
| `update_speed`, `update_density` 內的固定圓形發射源          | `main.py` $\rightarrow$ `solver.py` | 拔除寫死的 `sin(t)` 發射源，改為 `apply_brush(x, y, dx, dy, dye)` kernel；同時在 `step()` 中補入 `Vorticity Confinement` 與 `thermal buoyancy` kernel。 |
| `run_sim`（`matplotlib` 繪圖）                          | `main.py`（組員 2）                     | 整段移除，改用 `ti.ui.Window` 搭配 `color_mapping` kernel（將純量 `density` 映射至灰階或 `inferno` 色盤後輸出至 `canvas`）。                                   |

### 3. 兩人對接的共用介面（開工前先約定）

組員 1 與組員 2 只要先對齊以下 `FluidSolver` 的屬性與方法名稱，就能各自平行開發：

```python
@ti.data_oriented
class FluidSolver:
    def __init__(self, res=256):
        self.res = res
        # 統一約定：field[i, j] 的 i=水平x, j=垂直y，原點在左下角
        # 速度單位：網格格數/秒
        self.velocity = ti.Vector.field(2, dtype=ti.f32, shape=(res, res))
        self.density = ti.field(dtype=ti.f32, shape=(res, res))      # 維持 [0.0, 1.0]
        self.vorticity = ti.field(dtype=ti.f32, shape=(res, res))    # 供 false-color 延伸讀取
        self.ext_force = ti.Vector.field(2, dtype=ti.f32, shape=(res, res)) # step() 結束自動歸零

    # pos_x, pos_y 統一使用正規化 [0.0, 1.0]（直接對應 window.get_cursor_pos()）
    def add_interaction(self, pos_x, pos_y, vel_x, vel_y, dye_amount, radius=0.04): ...

    # 多預留 buoyancy 與 emitter_on，方便 Stage 1 與後續 Boids 模式調參
    def set_params(self, dt=0.016, vorticity_eps=2.0, viscosity=0.0001, buoyancy=1.0, emitter_on=True): ...

    # 外力/浮力 -> Vorticity -> Diffuse -> Advect(速度) -> Project -> Advect(密度)
    def step(self): ...

    def reset(self): ...
```

#### `FluidSolver` 在 `solver.py` 與 `main.py` 的關係

`FluidSolver` 的類別定義（所有 Navier-Stokes 物理求解程式碼）**只寫在組員 1 的 `solver.py` 裡面**；組員 2 的 `main.py` **不需要**複製貼上這段程式碼，而是透過 Python 的 `import` 語法直接引用。

兩支檔案的結構與分工關係如下：

**`solver.py`（組員 1 撰寫與維護）**

```python
import taichi as ti

@ti.data_oriented
class FluidSolver:
    def __init__(self, res=256):
        self.res = res
        self.velocity = ti.Vector.field(2, dtype=ti.f32, shape=(res, res))
        self.density = ti.field(dtype=ti.f32, shape=(res, res))
        # ... 其他場變數初始化

    def step(self):
        # 執行五階段 GPU kernel 計算
        pass
```

**`main.py`（組員 2 撰寫與維護）**

```python
import taichi as ti
from solver import FluidSolver  # 直接匯入組員 1 寫好的類別

ti.init(arch=ti.gpu)
solver = FluidSolver(res=256)   # 建立求解器物件

window = ti.ui.Window("2D Smoke Simulation", (512, 512))
canvas = window.get_canvas()

while window.running:
    # 1. 讀取滑鼠拖曳與 UI slider，呼叫 solver.add_interaction(...)
    # 2. 推進一個物理時間步
    solver.step()
    # 3. 讀取 solver.density 進行 color mapping 並顯示在視窗上
    window.show()
```
兩支檔案放在同一個專案資料夾內即可。組員 1 更新 `solver.py` 裡的演算法時，組員 2 完全不需要改動 `main.py` 的架構就能直接吃到最新的物理計算結果。
### 4. 改寫這份舊程式碼時必須修正的三個問題

1. **座標軸索引錯亂：** 舊程式用 `matplotlib` 的 `origin='upper'`，且 `speed[x][y]` 在某些函式代表列與行、在 `advect` 裡又直接拿 `x` 去減速度的第一分量 `speed[x][y][0]`，導致 $x, y$ 軸與速度向量 $(u, v)$ 容易轉置。改用 `ti.ui`（原點在左下角）時，需統一規定 `field[i, j]` 的 `i` 對應水平 $x$ 軸（`u`）、`j` 對應垂直 $y$ 軸（`v`）。
    
2. **網格放大後的數值比例失真：** 舊程式設定 `n = 48`、`d = 1`、`density = 100.0`，且擴散係數寫為 `a = d * visc * n * n`。當解析度提升至 `256` 或 `512` 時，$n^2$ 會暴增約 $30 \sim 110$ 倍，若 `d` 仍維持 `1` 會造成過度擴散；需將 `dt` 改為實際時間步長（如 `0.016`），並將 `density` 範圍正規化至 `[0.0, 1.0]` 以配合 `color mapping`。
    
3. **執行順序調整：** 舊程式在 `update_speed` 的順序是 `diffuse -> project -> advect -> project`。標準 `Stable Fluids` 管線應調整為「外力注入 $\rightarrow$ `Vorticity Confinement` $\rightarrow$ `Diffuse` $\rightarrow$ `Advect` $\rightarrow$ `Project`」，可省去一次多餘的 `Poisson` 求解，大幅提升 GPU 執行效率。
