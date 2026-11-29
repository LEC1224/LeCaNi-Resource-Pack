# LeCaNi Immersive Resource Pack

A 64× resource pack for Minecraft Java Edition 1.21.11. Hearthland contributes clover, rounded fieldstone and honey-brown oak. Honey Limestone contributes the softly carved surfaces and warm sandstone.

[Download the installable resource pack](LeCaNi%20Immersive%20Resource%20Pack-1.21.11.zip?raw=true). Place the ZIP in the instance’s `resourcepacks` folder and select it in **Options → Resource Packs**.

![Gray stone-brick cottage with a deepslate tile roof, oak beams and a sandstone well](authoring/previews/in-game.png)

[Compare the masonry and six server items with their original artwork](authoring/previews/material-and-item-comparison.png).

## Terrain

Ordinary stone is neutral gray. Stone bricks use eight illustrated ashlar faces in a running bond. Each stone spans 64 × 32 texels. Deepslate tiles span 16 × 8 texels. Sandstone has its own warm sediment bands.

Thirty-two natural blocks have four model choices with matching boundary texels and varying interiors. Three additional stone-brick families vary the dressed faces while keeping their joints aligned. The grass overlay supports biome tint, and deepslate keeps its placement axis.

## Server artwork

The firework is a Red Bull can. Marcusfras, LeCokeNi, nuggets, burgers, the crown and the gemstone-set tools carry their LeCaNi designs into the inventory. The English and Swedish item names use current game keys. Existing transit maps, screens, modular signs and server landmarks preserve their authored artwork. The Nether road map retains its 1024 × 768 pixels, and the Colosseum guide uses the full 256 × 256 composite recovered from the original Paint.NET file.

The pack includes clear glass and pane rims for vanilla play. Its optional connected-glass rules rebuild all 47 adjacency states for clear glass, 16 stained colors and tinted glass. The original server pack credits DnatorGames for its connected-glass design. This edition draws new rim artwork from the required neighbor states.

The draft combines original material and equipment illustrations with contour and surface reconstruction across the remaining game artwork. Animation timing, biome color lookup tables, trim palettes and GUI slice coordinates retain their game semantics.

## Source comparisons and rebuilding

[Every server PNG](authoring/server-texture-audit.csv) has an entry with its source hash, vanilla counterpart or nearest semantic reference, measured difference, interpretation and draft destination. [Layered source comparisons](authoring/layered-source-audit.csv) cover the nine Paint.NET files. [Vanilla coverage](authoring/vanilla-coverage.csv) records how each client texture is handled.

[Verification results](authoring/verification.json) cover 1,216 natural-texture joins. The opposite edges matched pixel for pixel in every tested pairing. The release ZIP was loaded in both a vanilla Java 1.21.11 world and a Fabric instance with Continuity. [Compare clear and blue stained glass in both clients](authoring/previews/connected-glass.png).

[Rebuild and verify the pack](authoring/README.md). The installable ZIP contains the game assets and pack metadata.
