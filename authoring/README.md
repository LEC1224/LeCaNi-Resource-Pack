# Building the draft

The checked-in master images are the editable inputs. The build uses Python, Pillow, NumPy and OpenCV. It reads the 1.21.11 client JAR, Prism’s vanilla asset index 29 and the LeCaNi server pack. Launch the commands from the root of this variant checkout.

```powershell
$prism = Join-Path $env:APPDATA 'PrismLauncher'
$jar = Join-Path $prism 'libraries/com/mojang/minecraft/1.21.11/minecraft-1.21.11-client.jar'
$assets = Join-Path $prism 'assets'
$serverPack = '../LeCaNi_Resource_Pack'
$zip = 'LeCaNi Immersive Resource Pack-1.21.11.zip'
py -3.8 authoring/build.py --server $serverPack --jar $jar --assets $assets
py -3.8 authoring/package_pack.py $zip
py -3.8 authoring/verify.py $zip $serverPack $jar $assets
```

The resource pack format is 75.0. The verifier opens the installable ZIP, checks every source PNG and archive entry, checks animation layouts and palette integrity, resolves variant models, examines every connected-glass state and compares both directions of every ordered natural texture pairing. It also checks that the road maps and custom paintings are pixel-recoverable and that ordinary stone, full-size bricks and deepslate tiles meet their material constraints.

The terrain and inventory studies were made with the built-in image generator. The [initial directions](art-direction.md), [finishing studies](finishing-studies.md) and [revision art prompts](revision-studies.md) document the artwork. The native swatches, including the first draft’s approved oak, are in the master library.

Revision checks also cover hand-only item-model routing, 64px tool silhouettes and depth bands, weighted plank choices, window and trapdoor geometry, glass sprite bindings, and residual four-texel grid lines on common construction blocks.

The revision 3 build also traces the effective block and item registries and writes per-resource audits for blocks, item definitions, interface sprites and special-renderer UVs. The verifier checks the package against the loose files, all new weighted choices and hand model states, paired chest edges, pottery motifs, bedding dyes, screen layouts and HUD animation frames.
