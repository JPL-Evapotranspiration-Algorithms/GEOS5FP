# Complete Queryable Variables Reference

Variables are defined in `GEOS5FP/variables.csv` (direct GEOS-5 FP variables) and `GEOS5FP/constants.py` (`COMPUTED_VARIABLES`). See also `GEOS5FP/VARIABLES_README.md`.

## Direct GEOS-5 FP Variables

### Soil and Vegetation

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `SM`, `SFMC` | Top layer soil moisture | `tavg1_2d_lnd_Nx` | `SFMC` | fraction ($\text{m}^3\,\text{m}^{-3}$) |
| `LAI` | Leaf area index | `tavg1_2d_lnd_Nx` | `LAI` | $\text{m}^2\,\text{m}^{-2}$ |
| `LHLAND` | Latent heat flux over land | `tavg1_2d_lnd_Nx` | `LHLAND` | $\text{W}\,\text{m}^{-2}$ |
| `EFLUX` | Total latent energy flux | `tavg1_2d_flx_Nx` | `EFLUX` | $\text{W}\,\text{m}^{-2}$ |

### Temperature

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `Ta`, `Ta_K` | Air temperature at 2 m | `tavg1_2d_slv_Nx` | `T2M` | $\text{K}$ |
| `Ts`, `Ts_K` | Surface skin temperature | `tavg1_2d_slv_Nx` | `TS` | $\text{K}$ |
| `Tmin`, `Tmin_K` | Minimum air temperature at 2 m | `inst3_2d_asm_Nx` | `T2MMIN` | $\text{K}$ |

### Pressure and Humidity

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `PS` | Surface pressure | `tavg1_2d_slv_Nx` | `PS` | $\text{Pa}$ |
| `Q` | Specific humidity at 2 m | `tavg1_2d_slv_Nx` | `QV2M` | $\text{kg}\,\text{kg}^{-1}$ |

### Wind

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `U2M` | Eastward wind component at 2 m | `inst3_2d_asm_Nx` | `U2M` | $\text{m}\,\text{s}^{-1}$ |
| `V2M` | Northward wind component at 2 m | `inst3_2d_asm_Nx` | `V2M` | $\text{m}\,\text{s}^{-1}$ |

### Atmospheric Composition

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `vapor_kgsqm` | Total precipitable water vapor | `inst3_2d_asm_Nx` | `TQV` | $\text{kg}\,\text{m}^{-2}$ |
| `vapor_gccm` | Total precipitable water vapor | `inst3_2d_asm_Nx` | `TQV` | $\text{g}\,\text{cm}^{-2}$ (`TQV / 10`) |
| `ozone_dobson` | Total column ozone | `inst3_2d_asm_Nx` | `TO3` | Dobson units ($\text{DU}$) |
| `ozone_cm` | Total column ozone | `inst3_2d_asm_Nx` | `TO3` | $\text{cm-atm}$ (`TO3 / 1000`) |
| `CO2SC`, `Ca` | Atmospheric $\text{CO}_2$ surface concentration | `tavg3_2d_chm_Nx` | `CO2SC` | $\text{ppmv}$ |
| `AOT` | Aerosol optical thickness (total extinction) | `tavg3_2d_aer_Nx` | `TOTEXTTAU` | dimensionless |
| `COT` | Cloud optical thickness | `tavg1_2d_rad_Nx` | `TAUTOT` | dimensionless |

### Radiation & Photosynthetically Active Radiation (PAR)

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `SWin` | Net surface downward shortwave flux | `tavg1_2d_rad_Nx` | `SWGNT` | $\text{W}\,\text{m}^{-2}$ |
| `SWTDN` | Top-of-atmosphere incident shortwave flux | `tavg1_2d_rad_Nx` | `SWTDN` | $\text{W}\,\text{m}^{-2}$ |
| `PARDR` | Surface downward direct beam PAR flux | `tavg1_2d_lnd_Nx` | `PARDR` | $\text{W}\,\text{m}^{-2}$ |
| `PARDF` | Surface downward diffuse PAR flux | `tavg1_2d_lnd_Nx` | `PARDF` | $\text{W}\,\text{m}^{-2}$ |

### Albedo Components

| Variable Name | Description | GEOS-5 FP Product | Raw Variable | Units |
| :--- | :--- | :--- | :--- | :--- |
| `ALBEDO` | Total surface albedo | `tavg1_2d_rad_Nx` | `ALBEDO` | fraction ($0\text{--}1$) |
| `ALBVISDR` | Direct beam visible surface albedo | `tavg1_2d_rad_Nx` | `ALBVISDR` | fraction ($0\text{--}1$) |
| `ALBVISDF` | Diffuse beam visible surface albedo | `tavg1_2d_rad_Nx` | `ALBVISDF` | fraction ($0\text{--}1$) |
| `ALBNIRDR` | Direct beam near-infrared surface albedo | `tavg1_2d_rad_Nx` | `ALBNIRDR` | fraction ($0\text{--}1$) |
| `ALBNIRDF` | Diffuse beam near-infrared surface albedo | `tavg1_2d_rad_Nx` | `ALBNIRDF` | fraction ($0\text{--}1$) |

## Computed / Derived Variables

| Variable Name | Description | Formula / Dependencies | Units |
| :--- | :--- | :--- | :--- |
| `Ta_C` | Air temperature at 2 m in Celsius | $T_a - 273.15$ (`Ta_K`) | $^{\circ}\text{C}$ |
| `Tmin_C` | Minimum air temperature at 2 m in Celsius | $T_{\min} - 273.15$ (`Tmin_K`) | $^{\circ}\text{C}$ |
| `RH` | Relative humidity (Magnus-Tetens formulation) | Derived from `Q`, `PS`, `Ta` | fraction ($0\text{--}1$) |
| `SVP_Pa` | Saturated vapor pressure | $610.8 \exp\!\left(\frac{17.27\, T_{a,C}}{T_{a,C} + 237.3}\right)$ (`Ta`) | $\text{Pa}$ |
| `Ea_Pa` | Actual vapor pressure | $\text{RH} \times \text{SVP}_{\text{Pa}}$ (`Q`, `PS`, `Ta`) | $\text{Pa}$ |
| `VPD_kPa` | Vapor pressure deficit | $\max(\text{SVP}_{\text{Pa}} - E_{a,\text{Pa}},\, 0) / 1000$ (`Q`, `PS`, `Ta`) | $\text{kPa}$ |
| `Td_K` | Dew point temperature in Kelvin | $T_a - (100 - 100 \cdot \text{RH}) / 5$ (`Q`, `PS`, `Ta`) | $\text{K}$ |
| `Td_C` | Dew point temperature in Celsius | $T_{d,K} - 273.15$ (`Q`, `PS`, `Ta`) | $^{\circ}\text{C}$ |
| `wind_speed_mps` | Horizontal wind speed magnitude at 2 m | $\sqrt{U_{2\text{M}}^2 + V_{2\text{M}}^2}$ (`U2M`, `V2M`) | $\text{m}\,\text{s}^{-1}$ |
| `PAR_proportion` | Visible / PAR direct albedo fraction | $\text{ALBVISDR} / \text{ALBEDO}$ | fraction ($0\text{--}1$) |
| `NIR_proportion` | Near-infrared direct albedo fraction | $\text{ALBNIRDR} / \text{ALBEDO}$ | fraction ($0\text{--}1$) |
| `PAR_albedo` | Combined direct + diffuse visible/PAR albedo | $\text{ALBVISDR} + \text{ALBVISDF}$ | fraction ($0\text{--}1$) |
| `NIR_albedo` | Combined direct + diffuse NIR albedo | $\text{ALBNIRDR} + \text{ALBNIRDF}$ | fraction ($0\text{--}1$) |
| `albedo_visible` | Visible surface albedo | `ALBVISDR` | fraction ($0\text{--}1$) |
| `albedo_NIR` | Near-infrared surface albedo | `ALBNIRDR` | fraction ($0\text{--}1$) |

*(Note: `NDVI` is also available as a raster method `GEOS5FP_connection.NDVI(time_UTC, geometry)` computed from `LAI` via* $\text{clip}(1.05 - e^{-0.5 \cdot \text{LAI}}, 0, 1)$*.)*

## Variable Aliases

| Alias | Canonical Variable | Description |
| :--- | :--- | :--- |
| `SM` | `SFMC` | Top layer soil moisture |
| `Ta` | `Ta_K` | Air temperature at 2 m in Kelvin |
| `Ts` | `Ts_K` | Surface temperature in Kelvin |
| `Tmin` | `Tmin_K` | Minimum temperature at 2 m in Kelvin |
| `Ca` | `CO2SC` | Atmospheric $\text{CO}_2$ concentration in ppmv |
| `vapor_kgsqm` / `vapor_gccm` | `TQV` | Precipitable water vapor (`vapor_gccm` scaled by $0.1$) |
| `ozone_dobson` / `ozone_cm` | `TO3` | Total column ozone (`ozone_cm` scaled by $0.001$) |

## Spatial & Temporal Resolution

* **Native Spatial Grid:** Global latitude/longitude grid (`EPSG:4326`) at $0.3125^{\circ}$ longitude $\times$ $0.25^{\circ}$ latitude ($\approx 27.4\text{ km}$).
* **Temporal Cadence:**
  * `tavg1_*`: Hourly time-averaged granules centered at `:30` past each hour (`00:30`, `01:30`, ..., `23:30` UTC).
  * `tavg3_*`: 3-hourly time-averaged granules centered at `01:30`, `04:30`, `07:30`, `10:30`, `13:30`, `16:30`, `19:30`, `22:30` UTC.
  * `inst3_*`: 3-hourly instantaneous granules at `00:00`, `03:00`, `06:00`, `09:00`, `12:00`, `15:00`, `18:00`, `21:00` UTC.

## Programmatic Variable Discovery

```python
from GEOS5FP.constants import GEOS5FP_VARIABLES, COMPUTED_VARIABLES, VARIABLE_TRANSFORMATIONS

print("Direct variables:", sorted(GEOS5FP_VARIABLES.keys()))
print("Computed variables:", sorted(COMPUTED_VARIABLES))
print("Unit transformations:", sorted(VARIABLE_TRANSFORMATIONS.keys()))
```
