# External tables (not redistributed)

Place these two files here (or point `AUTOHEAT_EMDAT_XLSX` / `AUTOHEAT_QUILCAILLE_TABLE` at them):

| File | Content | How to get it |
|---|---|---|
| `emdat_heatwaves_2000_2025.xlsx` | EM-DAT disaster records, disaster type *Extreme temperature / Heat wave*, 2000–2025, all countries | Register at <https://public.emdat.be>, filter *Natural → Meteorological → Extreme temperature → Heat wave*, years 2000–2025, export as Excel. EM-DAT's terms of use do not allow redistribution. The column `DisNo.` is used to match events. |
| `Quilcaille_suppl_table.xlsx` | Supplementary table of Quilcaille et al. (EM-DAT heatwaves attributed with the extended-WWA method) | Download the supplementary information of Quilcaille et al. and save the table listing the EM-DAT events (the sheet containing the row "Disaster number in EM-DAT"). |

The EM-DAT event geometries and time windows used by `src/validate_emdat_floor.py`
(through `src/functions_Yann.py`) were prepared by Y. Quilcaille; see the main README.
