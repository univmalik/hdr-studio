# Local camera-transform asset

Download the official **Osmo Action 6 D-Log M to Rec.709 LUT** from the [DJI Osmo Action 6 downloads page](https://www.dji.com/osmo-action-6/downloads), extract the `.cube` file, and place it in this directory as:

```text
assets/DJI_OSMO_Action_6_D-LogM_to_Rec709.cube
```

Required SHA-256:

```text
1972eb9b05699ba19d4aaa67aaa5fb00b46935c60ba9219183289f79e044cbb2
```

The LUT is a separately downloaded third-party asset and is not included in this source repository. Keep it unmodified. HDR Studio derives its explicitly approximate Action 6 camera transform from this model-specific LUT; the Gold 200 and Ektar 100 models use that verified input reference.

The local asset remains excluded by `.gitignore`. No video recordings or finished renders are needed to build the editor.
