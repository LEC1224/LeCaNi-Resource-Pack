# LeCaNi Immersive Resource Pack

A 64× resource pack for Minecraft Java Edition 1.21.11. Revision 3 keeps Hearthland’s clover and honey-brown oak, Honey Limestone’s cut surfaces, and the material identities of the LeCaNi server.

[Download the installable resource pack](LeCaNi%20Immersive%20Resource%20Pack-1.21.11.zip?raw=true). Place the ZIP in the instance’s `resourcepacks` folder and select it in **Options → Resource Packs**.

![Revised oak flooring, masonry and furnishings in Minecraft Java 1.21.11](authoring/previews/in-game-r3.png)

[Compare the first and second drafts](authoring/previews/revision-comparison.png). [Compare six signature items with their server originals](authoring/previews/material-and-item-comparison.png).

## Terrain

Ordinary stone is neutral gray. Stone bricks and deepslate bricks both span 64 × 32 texels. Slate has rounded shoulders and layered faces. Deepslate tiles span 16 × 8 texels. The server cobblestone has three staggered courses of smaller, irregular dressed stones. Sandstone has warm sediment bands.

Thirty-two natural blocks have four model choices with matching boundary texels. Eight plank faces per wood species vary the grain and occasional board ends. Six oak faces use uninterrupted cuts of the original honey-colored grain. The other two each have a single three-pixel-wide pin knot. Their combined weight gives a one-in-32 chance per full plank block. [Compare the original and revised oak](authoring/previews/oak-r3.png). Stairs, slabs, fences, gates and bark use position-based variants where their models use the corresponding material. The grass overlay supports biome tint, and deepslate keeps its placement axis.

Door faces are drawn together at 64 × 128 across all 17 door and trapdoor materials. The oak and birch doors preserve their server window proportions. Fittings, catches and glass rebates carry through to the matching inventory icons.

## Server artwork

The firework is a Red Bull can. Marcusfras, LeCokeNi, nuggets, burgers, the crown and the gemstone-set tools carry their LeCaNi designs into the inventory. The English and Swedish item names use current game keys. Existing transit maps, screens, modular signs and server landmarks preserve their authored artwork. The Nether road map retains its 1024 × 768 pixels, and the Colosseum guide uses the full 256 × 256 composite recovered from the original Paint.NET file.

Clear and stained panes form a continuous sheet in vanilla. Their exposed edges have slim rims, and a weighted selection adds occasional short glints. The optional connected-glass rules provide 47 adjacency states for clear glass, 16 stained colors and tinted glass. The original server pack credits DnatorGames for its connected-glass design. [View the glass test](authoring/previews/connected-glass.png).

All 35 standard swords, picks, axes, shovels and hoes use shaped geometry in either hand. Cutting edges are 0.18 model units thick. Ridges, handles and sockets use thicker sections. Inventory, display frames and dropped items use the original illustrations. [View the in-game profiles](authoring/previews/tool-profiles.png).

Revision 3 adds held geometry to 312 more items, including shears, spears, bows and buckets. State-dependent items keep their different cast, draw, loaded and tinted appearances. [Compare the held profiles](authoring/previews/held-depth-r3.png). [View the inventory illustrations](authoring/previews/r3-items.png).

Ores, growing crops, textiles, clay, coral and masonry have 436 faces across 115 materials in this pass. Chests, beds, pottery and signs use their dedicated model textures. [Block audit](authoring/r3-block-audit.csv). [Special-renderer audit](authoring/r3-special-audit.csv).

Workstation screens, inventory slots, recipe controls, status effects and map symbols use the same material palette. Window backgrounds stay quiet behind text. Animation timing, biome color lookups, trim palettes and GUI slice coordinates retain their game semantics. [View the inventory and chest in Java](authoring/previews/in-game-ui-r3.png). [UI audit](authoring/r3-ui-audit.csv).

## Source comparisons and rebuilding

[Every server PNG](authoring/server-texture-audit.csv) has an entry with its source hash, vanilla counterpart or nearest semantic reference, measured difference, interpretation and draft destination. [Layered source comparisons](authoring/layered-source-audit.csv) cover the nine Paint.NET files. [Vanilla coverage](authoring/vanilla-coverage.csv) records how each client texture is handled.

The registry check follows all 1,168 blockstates and 1,505 item definitions through their models and texture references. Tests cover 9,844 mixed edge comparisons in the new block pass, 2,575 placement choices, item silhouettes, 100 UI state comparisons and the earlier glass and masonry checks. The release ZIP was loaded in vanilla Java 1.21.11 and with Fabric and Continuity. [Verification results](authoring/verification.json). [Registry audit](authoring/r3-registry-audit.csv).

[Rebuild and verify the pack](authoring/README.md). The installable ZIP contains the game assets and pack metadata.
