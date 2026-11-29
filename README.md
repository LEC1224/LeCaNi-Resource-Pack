# LeCaNi Immersive Resource Pack

A 64× resource pack for Minecraft Java Edition 1.21.11. Revision 2 keeps Hearthland’s clover and honey-brown oak, Honey Limestone’s cut surfaces, and the material identities of the LeCaNi server.

[Download the installable resource pack](LeCaNi%20Immersive%20Resource%20Pack-1.21.11.zip?raw=true). Place the ZIP in the instance’s `resourcepacks` folder and select it in **Options → Resource Packs**.

![Revised oak joinery, masonry and workshop windows in Minecraft Java 1.21.11](authoring/previews/in-game.png)

[Compare the first and second drafts](authoring/previews/revision-comparison.png). [Compare six signature items with their server originals](authoring/previews/material-and-item-comparison.png).

## Terrain

Ordinary stone is neutral gray. Stone bricks and deepslate bricks both span 64 × 32 texels. Slate has rounded shoulders and layered faces. Deepslate tiles span 16 × 8 texels. The server cobblestone has three staggered courses of smaller, irregular dressed stones. Sandstone has warm sediment bands.

Thirty-two natural blocks have four model choices with matching boundary texels. Eight plank faces per wood species vary the grain and occasional board ends. Six oak faces use the original honey-colored open grain. The other two each carry one small twig, together selected on about one in fourteen full oak plank blocks. Stairs, slabs, fences, gates and bark use position-based variants where their models use the corresponding material. The grass overlay supports biome tint, and deepslate keeps its placement axis.

Door faces are drawn together at 64 × 128 across all 17 door and trapdoor materials. The oak and birch doors preserve their server window proportions. Fittings, catches and glass rebates carry through to the matching inventory icons.

## Server artwork

The firework is a Red Bull can. Marcusfras, LeCokeNi, nuggets, burgers, the crown and the gemstone-set tools carry their LeCaNi designs into the inventory. The English and Swedish item names use current game keys. Existing transit maps, screens, modular signs and server landmarks preserve their authored artwork. The Nether road map retains its 1024 × 768 pixels, and the Colosseum guide uses the full 256 × 256 composite recovered from the original Paint.NET file.

Clear and stained panes form a continuous sheet in vanilla. Their exposed edges have slim rims, and a weighted selection adds occasional short glints. The optional connected-glass rules provide 47 adjacency states for clear glass, 16 stained colors and tinted glass. The original server pack credits DnatorGames for its connected-glass design. [View the glass test](authoring/previews/connected-glass.png).

All 35 standard swords, picks, axes, shovels and hoes use shaped geometry in either hand. Cutting edges are 0.18 model units thick. Ridges, handles and sockets use thicker sections. Inventory, display frames and dropped items use the original illustrations. [View the in-game profiles](authoring/previews/tool-profiles.png).

Hoppers, shulker shells, lanterns, wiring and workstation faces use new material artwork. Another 694 block faces use their source color regions and native material studies. Animation timing, biome color lookups, trim palettes and GUI slice coordinates retain their game semantics.

## Source comparisons and rebuilding

[Every server PNG](authoring/server-texture-audit.csv) has an entry with its source hash, vanilla counterpart or nearest semantic reference, measured difference, interpretation and draft destination. [Layered source comparisons](authoring/layered-source-audit.csv) cover the nine Paint.NET files. [Vanilla coverage](authoring/vanilla-coverage.csv) records how each client texture is handled.

[Verification results](authoring/verification.json) cover texture coverage, all 35 tool silhouettes, door openings, glass, masonry proportions and 1,216 natural-texture joins. The edges matched pixel for pixel in every tested pairing. The release ZIP was loaded in a vanilla Java 1.21.11 world and a Fabric instance with Continuity.

[Rebuild and verify the pack](authoring/README.md). The installable ZIP contains the game assets and pack metadata.
