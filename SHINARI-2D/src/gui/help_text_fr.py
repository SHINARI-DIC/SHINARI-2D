"""
help_text_fr.py
===============
French version of the quick and detailed manuals.

This module has no imports and only defines the manual bodies as strings.
``help_text.py`` imports them and adds the CSS, so the dependency runs one
way (no circular import). An empty body makes ``get_help()`` use the English
manual.

Translation notes
-----------------
- Translated from the English manuals (``_SIMPLE_BODY_EN`` in ``help_text.py``
  and ``help_text_detailed_en.py``). The sections, ``sec-N``/``qs-…``/``toc``
  anchors and HTML tags mirror the English bodies one-to-one; the figures are
  in ``assets/manual/fr/``.
- GUI label wording follows ``src/i18n_catalog_fr.py:FR``.
- Use French number formatting, guillemets and no-break spaces before
  ``: ; ! ?``.
"""

SIMPLE_MANUAL_FR_BODY = """
<h1>SHINARI-2D — Manuel simplifié</h1>
<p>La corrélation d’images numériques (CIN) apparie le motif des images pour calculer les déplacements et les déformations. Ce manuel vous guide dans votre première analyse avec SHINARI-2D, en suivant l’ordre des écrans.</p>
<p><b>Ce dont vous avez besoin</b>\u00a0: au moins deux images d’une éprouvette présentant un motif de surface, prises avant et après déformation. Une surface sans motif ne peut pas être appariée. Si vous n’avez pas d’images à disposition, essayez les mêmes étapes avec <code>SHINARI-Logo-2D.tif</code> dans le dossier <code>samples</code> fourni.</p>
<p><b>Premier lancement</b>\u00a0: l’exemple fourni s’ouvre. Il montre un exemple d’affichage des résultats. Lorsque vous ouvrez vos propres images, elles remplacent l’exemple et les paramètres d’analyse reprennent leurs valeurs par défaut.</p>
<p>Si la boîte de dialogue <b>Choix du mode d’analyse</b> s’ouvre plus tard, cliquez sur <b>Mode standard</b>.</p>
<p><b>Repères des figures</b>\u00a0: chaque repère dans une figure indique la section et l’étape. Par exemple, 3-2 correspond à l’étape 2 de la section 3.</p>
<p>Sommaire\u00a0: <a href="#qs-1">1. Ouvrir les données</a> / <a href="#qs-2">2. Choisir la plage d’images</a> / <a href="#qs-3">3. Définir la région et les paramètres</a> / <a href="#qs-4">4. Analyser et examiner les résultats</a> / <a href="#qs-5">5. Exporter et enregistrer</a> / <a href="#qs-keys">Raccourcis clavier</a></p>
<a name="qs-1"></a><h2>1. Ouvrir les données</h2>
<p>Chargez les images à analyser. La figure 1 montre les commandes.</p>
<ol>
<li>Ouvrez l’onglet <b>Entrée</b> à gauche. Si un onglet est masqué, cliquez sur les flèches à l’extrémité droite de la rangée d’onglets.</li>
<li>Cliquez sur <b>Ouvrir une vidéo / TIFF</b> pour une vidéo ou un TIFF multipage, ou sur <b>Ouvrir un dossier d’images</b> pour un dossier d’images.</li>
<li>Dans la boîte de dialogue qui s’ouvre, choisissez le fichier ou le dossier.</li>
</ol>
<p>La première image apparaît à droite. Vous pouvez ouvrir des vidéos AVI, MP4, MOV et MKV ainsi que des images TIFF, PNG, JPEG et BMP. L’ouverture d’un dossier charge les images situées directement dans celui-ci, dans l’ordre numérique de leurs noms de fichier.</p>
<p><img src="fr/qs_1_input.png" style="max-width:100%"></p>
<p>Figure 1. Boutons d’ouverture des données dans l’onglet Entrée</p>
<a name="qs-2"></a><h2>2. Choisir la plage d’images</h2>
<p>La plage d’images est l’ensemble des images utilisées pour l’analyse. Définissez-la sous <b>Plage / échelle</b> dans l’onglet <b>Entrée</b>. La figure 2 montre son emplacement. La numérotation des images commence à 0.</p>
<ol>
<li>Dans <b>Début</b>, saisissez le numéro de l’image avant déformation. Si la première image est prise avant déformation, conservez la valeur par défaut de 0.</li>
<li>Vérifiez le champ <b>Fin</b>. La valeur par défaut, <b>Jusqu’à la fin</b>, permet d’analyser jusqu’à la dernière image. Pour vous arrêter plus tôt, saisissez un numéro. L’image dont vous saisissez le numéro dans <b>Fin</b> n’est pas incluse.</li>
<li>Vérifiez le champ <b>Intervalle entre images</b>. Pour votre première analyse, conservez la valeur par défaut de 1. Avec la valeur 1, toutes les images sont utilisées\u00a0; avec la valeur 2, une image sur deux.</li>
</ol>
<p>L’image indiquée dans <b>Début</b> devient l’image de référence. Par définition, son déplacement est nul et les autres images sont appariées avec elle.</p>
<p>Vous pouvez effectuer l’analyse en laissant <b>Fréquence d’images [fps]</b> et <b>Échelle mm/px</b> sur <b>Non défini</b>. <b>Fréquence d’images [fps]</b> est le nombre d’images enregistrées par seconde et <b>Échelle mm/px</b> est la taille physique d’un pixel.</p>
<p><img src="fr/qs_2_region.png" style="max-width:100%"></p>
<p>Figure 2. Plage d’images et ROI dans l’onglet Entrée, et rectangle sur l’image à droite</p>
<a name="qs-3"></a><h2>3. Définir la région et les paramètres</h2>
<p>La région d’intérêt (ROI) est la partie de l’image où le déplacement est calculé. En délimitant uniquement l’éprouvette, vous supprimez les points de mesure situés à l’extérieur de celle-ci. Pour analyser toute l’image, passez à l’étape 4. La figure 2 montre les étapes 1–3 et la figure 3 montre les étapes 4–6.</p>
<ol>
<li>Sous <b>Région d’intérêt (ROI)</b> dans l’onglet <b>Entrée</b>, cochez <b>Activer la ROI</b>.</li>
<li>Cliquez sur <b>Tracer un rectangle</b>. Si le bouton n’est pas visible, faites défiler l’onglet de gauche vers le bas.</li>
<li>Sur l’image à droite, faites glisser le pointeur pour délimiter l’éprouvette. Un rectangle marque la région délimitée.</li>
<li>Ouvrez l’onglet <b>Analyse</b>.</li>
<li>Vérifiez les champs <b>Imagette</b>, <b>Pas de grille</b> et <b>Zone de recherche</b>. Pour votre première analyse, conservez les valeurs par défaut\u00a0: imagette de 21\u00a0px, pas de grille de 10\u00a0px et zone de recherche de 30\u00a0px.</li>
<li>Si l’éprouvette se déplace de plus de 30\u00a0px entre deux images consécutives, définissez une <b>Zone de recherche</b> supérieure à ce déplacement.</li>
</ol>
<p><img src="fr/qs_3_settings.png" style="max-width:100%"></p>
<p>Figure 3. Les trois champs de l’onglet Analyse</p>
<table><tr><th>Champ</th><th>Signification</th></tr>
<tr><td><b>Imagette</b></td><td>Longueur du côté de la petite région carrée utilisée pour apparier le motif.</td></tr>
<tr><td><b>Pas de grille</b></td><td>Espacement des points de mesure. Un point de mesure est un point où le déplacement est calculé. Les points forment une grille à l’intérieur de la région.</td></tr>
<tr><td><b>Zone de recherche</b></td><td>Distance de recherche d’une imagette. La recherche s’étend sur cette distance vers le haut, le bas, la gauche et la droite à partir de la position de l’imagette trouvée dans l’image précédente.</td></tr>
</table>
<p>La section 4 explique comment vérifier après l’analyse que l’imagette est suffisamment grande.</p>
<div class="tip"><b>Si vous hésitez sur la taille de l’imagette</b>\u00a0: l’optimisation compare plusieurs tailles sur les images chargées. Cette étape est facultative. Définissez la région, puis cliquez sur <b>Lancer l’optimisation</b> dans l’onglet <b>Optimisation</b>. Par défaut, la plage <b>Imagette</b> va de 9 à 49\u00a0px. Si une taille satisfait aux critères, l’écran des résultats affiche la taille d’imagette recommandée. Une recommandation provisoire signifie que l’appariement échoue en certains points. La taille recommandée n’est pas appliquée automatiquement. Saisissez vous-même la valeur que vous retenez dans le champ <b>Imagette</b> de l’onglet <b>Analyse</b>. Si aucune taille n’est recommandée, lisez la raison affichée et, si nécessaire, élargissez la plage des tailles avant de relancer la comparaison.</div>
<a name="qs-4"></a><h2>4. Analyser et examiner les résultats</h2>
<p>Lancez l’analyse, vérifiez le suivi et les valeurs de corrélation, puis affichez les déplacements et les déformations. La figure 4 montre les étapes 1–2 et la figure 5 montre les étapes 4–8.</p>
<ol>
<li>Ouvrez l’onglet <b>Exécution</b>.</li>
<li>Cliquez sur <b>Lancer l’analyse</b>. Le bouton devient <b>Arrêter l’analyse</b> pendant l’analyse.</li>
<li>Lorsque la boîte de dialogue de fin s’ouvre, cliquez sur <b>OK</b>.</li>
<li>Dans <b>Affichage</b> sous l’image à droite, choisissez <b>Centre de l’imagette (position suivie)</b>. Une croix apparaît à chaque point de mesure.</li>
<li>Déplacez le curseur sous l’image et vérifiez que chaque croix suit la même partie du motif. Si une croix quitte brusquement le détail qu’elle suivait, vérifiez l’appariement à cet endroit. L’image à l’extrémité gauche du curseur est l’image de référence\u00a0: elle n’affiche donc ni croix ni résumé de corrélation.</li>
<li>Vérifiez les couleurs des croix et le résumé de corrélation sous l’image.</li>
<li>Dans <b>Affichage</b>, choisissez <b>Cartographie</b>.</li>
<li>Dans <b>Champ</b>, choisissez la grandeur à afficher.</li>
</ol>
<p><img src="fr/qs_4_run.png" style="max-width:100%"></p>
<p>Figure 4. Boutons d’analyse et d’enregistrement dans l’onglet Exécution</p>
<p><img src="fr/qs_5_results.png" style="max-width:100%"></p>
<p>Figure 5. Résultats d’analyse avec Affichage et Champ</p>
<p><b>Interprétation de l’étape 6</b>\u00a0: la valeur de corrélation indique la qualité de la correspondance du motif. Plus elle est proche de 1, meilleure est la correspondance. Une valeur manquante indique un point dont le déplacement n’a pas pu être calculé. Le tableau donne la signification des couleurs des croix.</p>
<table><tr><th>Couleur de la croix</th><th>Signification</th></tr>
<tr><td><span class="good">Vert</span></td><td>Valeur de corrélation élevée</td></tr>
<tr><td><span class="mid">Jaune</span></td><td>Valeur de corrélation proche du <b>Seuil de corrélation</b></td></tr>
<tr><td><span class="bad">Rouge</span></td><td>Valeur de corrélation inférieure au <b>Seuil de corrélation</b>, ou valeur manquante</td></tr>
</table>
<p><b>Seuil de corrélation</b> est fixé à 0,50 par défaut. Cette valeur modifie uniquement les couleurs et le résumé, pas les valeurs de l’analyse. Le résumé «\u00a0Corrélation\u00a0: 2403 / 2500 ≥ seuil (96.1\u00a0%) @ 0.50 | moyenne 0.9405\u00a0» sous l’image signifie que 2\u00a0403 des 2\u00a0500 points de mesure ont une valeur de corrélation supérieure ou égale à 0,50. Le dénominateur inclut les points dont la valeur est manquante. La moyenne porte sur les valeurs de corrélation finies, y compris les zéros aux points dont le déplacement est manquant.</p>
<p>Une valeur de corrélation élevée ne garantit pas l’exactitude du déplacement. Vérifiez-la en même temps que le mouvement des croix à l’étape 5.</p>
<p><b>Interprétation de l’étape 8</b>\u00a0: l’origine se trouve en haut à gauche de l’image, l’axe x est dirigé vers la droite et l’axe y vers le bas. Une valeur V positive signifie que le point s’est déplacé vers le bas dans l’image. Un point dont la valeur est manquante n’a pas de couleur, laissant ainsi apparaître l’image.</p>
<table><tr><th>Principaux éléments de <b>Champ</b></th><th>Grandeur</th></tr>
<tr><td>U, V</td><td>Déplacements selon x et y, en px.</td></tr>
<tr><td>Exx, Eyy</td><td>Déformations normales selon x et y.</td></tr>
<tr><td>Exy</td><td>Déformation de cisaillement.</td></tr>
<tr><td>Corrélation</td><td>Valeur de corrélation.</td></tr>
</table>
<p>Modifiez la plage de couleurs avec <b>Min</b> et <b>Max</b> sous l’image à droite.</p>
<p><b>Si les résultats semblent incorrects</b>\u00a0: modifiez le paramètre comme indiqué dans le tableau, puis cliquez à nouveau sur <b>Lancer l’analyse</b> dans l’onglet <b>Exécution</b>. Si une boîte de dialogue de confirmation concernant les modifications non enregistrées s’ouvre, cliquez sur <b>Oui</b> pour abandonner les résultats actuels. Pour les conserver, cliquez sur <b>Non</b> et enregistrez-les comme indiqué à la section 5.</p>
<table><tr><th>Ce que vous observez</th><th>Paramètre à modifier</th></tr>
<tr><td>Des croix en dehors de l’éprouvette</td><td>Cochez <b>Activer la ROI</b> dans l’onglet <b>Entrée</b>, puis utilisez <b>Tracer un rectangle</b> pour délimiter uniquement l’éprouvette.</td></tr>
<tr><td>De nombreuses croix rouges ou des zones sans couleur sur l’éprouvette</td><td>Augmentez la valeur du champ <b>Imagette</b> dans l’onglet <b>Analyse</b>, par exemple à 31\u00a0px.</td></tr>
<tr><td>Des croix sautent au lieu de suivre le motif</td><td>Définissez une <b>Zone de recherche</b> supérieure au déplacement entre deux images consécutives dans l’onglet <b>Analyse</b>.</td></tr>
</table>
<a name="qs-5"></a><h2>5. Exporter et enregistrer</h2>
<p>Exportez les valeurs dans un fichier CSV et enregistrez votre travail sous forme de projet. La figure 4 montre les boutons.</p>
<ol>
<li>Cliquez sur <b>CSV par imagette</b> dans l’onglet <b>Exécution</b>.</li>
<li>Dans la boîte de dialogue qui s’ouvre, activez les composantes à exporter et cliquez sur <b>Enregistrer</b>.</li>
<li>Choisissez la destination et le nom du fichier, puis enregistrez. Les valeurs de tous les points de mesure pour toutes les images sont enregistrées dans un seul fichier CSV. Lorsque la boîte de dialogue de fin s’ouvre, cliquez sur <b>OK</b>.</li>
<li>Cliquez sur <b>Enregistrer sous</b> et enregistrez le projet. Un projet est un fichier <code>.dicproj</code> qui contient les paramètres et les résultats de l’analyse.</li>
</ol>
<p>Dans le fichier CSV, la colonne <code>Movie Frame</code> commence à 1\u00a0: chaque valeur correspond donc au numéro de l’image affiché à l’écran plus 1. Les en-têtes des trois premières colonnes sont en anglais\u00a0; les en-têtes suivants contiennent des libellés en japonais. Le fichier utilise l’encodage cp932. Le §11.4 du manuel détaillé présente l’organisation des colonnes.</p>
<p>Seule l’image de référence est enregistrée dans le projet\u00a0; conservez donc la vidéo ou les images d’origine. Pour ouvrir un projet enregistré, cliquez sur <b>Ouvrir un projet</b> dans l’onglet <b>Exécution</b>. Si le bouton n’est pas visible, faites défiler l’onglet de gauche vers le bas.</p>
<a name="qs-keys"></a><h2>Raccourcis clavier</h2>
<table><tr><th>Touche</th><th>Action</th></tr>
<tr><td>Ctrl+O</td><td>Ouvrir une vidéo / TIFF</td></tr>
<tr><td>Ctrl+E</td><td>CSV par imagette</td></tr>
<tr><td>Ctrl+S</td><td>Enregistrer le projet</td></tr>
<tr><td>F1 / Maj+F1</td><td>Manuel simplifié / Manuel détaillé</td></tr>
<tr><td>Espace / Gauche / Droite</td><td>Lire et mettre en pause / passer à l’image précédente ou suivante</td></tr>
</table>
<p>Cliquez une fois sur l’image avant d’appuyer sur Espace. Si vous venez d’utiliser un bouton ou une liste, Espace agit sur cette commande.</p>
<p>Le §6 du manuel détaillé explique les paramètres, les §13 et §14 expliquent l’affichage des résultats et le §30 explique la marche à suivre en cas de problème. Appuyez sur Maj+F1 pour ouvrir le manuel détaillé.</p>
"""

DETAILED_MANUAL_FR_BODY = """

<h1>SHINARI-2D — Manuel détaillé</h1>

<p>SHINARI-2D mesure les déplacements et les déformations par corrélation d’images numériques (CIN)\u00a0: il apparie les motifs des
images prises avant et après déformation.</p>

<p>Dans ce manuel, la zone rectangulaire à analyser est appelée région d’intérêt (ROI). La méthode standard
d’appariement est la corrélation croisée centrée normalisée (ZNCC). Les fonctions disponibles uniquement en mode laboratoire portent la mention
<b>[mode laboratoire uniquement]</b>. Le §1.2 décrit le mode laboratoire.</p>

<a name="toc"></a>
<h2>Sommaire</h2>
<ul>
  <li><a href="#sec-1">1. Présentation</a></li>
  <li><a href="#sec-2">2. Données d’entrée</a></li>
  <li><a href="#sec-3">3. Plage / échelle</a></li>
  <li><a href="#sec-4">4. Construction d’une image de référence</a></li>
  <li><a href="#sec-5">5. Région d’intérêt (ROI)</a></li>
  <li><a href="#sec-6">6. Paramètres CIN</a></li>
  <li><a href="#sec-7">7. Affinement sous-pixel</a></li>
  <li><a href="#sec-8">8. Paramètres muDIC [mode laboratoire uniquement]</a></li>
  <li><a href="#sec-9">9. Optimisation</a></li>
  <li><a href="#sec-10">10. Exécution</a></li>
  <li><a href="#sec-11">11. Exportation</a></li>
  <li><a href="#sec-12">12. Choix du mode d’enregistrement</a></li>
  <li><a href="#sec-13">13. Modes d’affichage</a></li>
  <li><a href="#sec-14">14. Seuil de corrélation et coloration</a></li>
  <li><a href="#sec-15">15. Post-traitement / correction</a></li>
  <li><a href="#sec-16">16. Filtre temporel</a></li>
  <li><a href="#sec-17">17. Estimation temporelle pondérée par la corrélation [mode laboratoire uniquement]</a></li>
  <li><a href="#sec-18">18. Mode d’incompressibilité [mode laboratoire uniquement]</a></li>
  <li><a href="#sec-19">19. Barre de couleurs</a></li>
  <li><a href="#sec-20">20. Zoom et options d’affichage</a></li>
  <li><a href="#sec-21">21. Résultats de l’optimisation</a></li>
  <li><a href="#sec-22">22. Barre d’état et menus</a></li>
  <li><a href="#sec-23">23. Prétraitement des images</a></li>
  <li><a href="#sec-24">24. Analyse par lots</a></li>
  <li><a href="#sec-25">25. Unité de calcul</a></li>
  <li><a href="#sec-26">26. Menu Paramètres</a></li>
  <li><a href="#sec-27">27. Clavier et souris</a></li>
  <li><a href="#sec-28">28. Fichier journal</a></li>
  <li><a href="#sec-29">29. Choix des paramètres d’analyse</a></li>
  <li><a href="#sec-30">30. Dépannage</a></li>
  <li><a href="#sec-31">31. Noms des méthodes d’analyse</a> / <a href="#method-references">Références</a></li>
  <li><a href="#sec-a">Annexe A\u00a0: libellés de l’interface</a></li>
  <li><a href="#sec-b">Annexe B\u00a0: glossaire</a></li>
</ul>

<a name="sec-1"></a>
<h2>1. Présentation</h2>
<p><b>SHINARI</b> signifie <b>S</b>oftware <b>H</b>arnessing <b>I</b>mages for <b>N</b>umerical <b>A</b>nalysis and <b>R</b>esult <b>I</b>nterpretation. Ce nom fait aussi écho au mot japonais <i>shinari</i>, qui désigne la flexion souple d’un matériau sous charge.</p>
<p>SHINARI-2D propose deux modes d’analyse\u00a0: le mode standard et le mode laboratoire. Le mode standard utilise ZNCC. Le mode laboratoire propose également
muDIC et des fonctions supplémentaires, énumérées au §1.2.</p>
<ul>
  <li><b>ZNCC</b> — apparie chaque imagette par une corrélation croisée insensible aux différences de
      luminosité moyenne et de contraste.</li>
  <li><b>muDIC</b> <b>[mode laboratoire uniquement]</b> — CIN globale avec interpolation par B-splines, qui produit un champ de déplacement lisse
      fondé sur des éléments. Le §8 indique les étapes d’installation.</li>
</ul>

<h3>1.1 Premier lancement et projets</h3>
<ul>
  <li>Au premier lancement, l’exemple fourni <code>SHINARI-Logo-2D.dicproj</code> s’ouvre. <b>Enregistrer</b> n’écrase pas le fichier
      d’exemple fourni. Pour conserver l’exemple, choisissez une destination avec <b>Enregistrer sous</b>.</li>
  <li>L’ouverture de votre propre vidéo ou de vos propres images dans l’onglet de l’exemple rétablit les valeurs par défaut des paramètres d’analyse. Après le
      chargement d’un préréglage d’analyse, ses paramètres sont conservés lorsque vous ouvrez vos propres données d’entrée.</li>
  <li>Chargez un préréglage de prétraitement après avoir ouvert vos propres données d’entrée. Si vous le chargez d’abord dans l’onglet de l’exemple, les paramètres de prétraitement retrouvent
      leurs valeurs par défaut à l’ouverture des données d’entrée.</li>
  <li><b>Analyse par lots</b> ne démarre pas avec les paramètres de l’exemple fourni. Ouvrez d’abord vos propres données d’entrée dans l’onglet
      <b>Analyse individuelle</b>, ou chargez un préréglage d’analyse avec <b>Charger depuis un fichier</b> dans l’onglet
      <b>Analyse par lots</b>.</li>
</ul>

<h3>1.2 Mode standard et mode laboratoire</h3>
<p>Le mode standard analyse toujours avec ZNCC et <b>Estimation initiale incrémentale</b>.</p>
<p>Pour passer en mode laboratoire, choisissez <b>Paramètres &rarr; Mode d’analyse &rarr; Mode laboratoire</b>. Le mode laboratoire propose également les
fonctions suivantes.</p>
<table>
  <tr><th>Fonction</th><th>Section</th></tr>
  <tr><td>Analyse progressive</td><td>§6.3</td></tr>
  <tr><td>Corrélation incrémentale et prédiction du mouvement global</td><td>§6.6</td></tr>
  <tr><td>Désactivation d’<b>Estimation initiale incrémentale</b></td><td>§6.7</td></tr>
  <tr><td>Lissage du déplacement σ</td><td>§6.8</td></tr>
  <tr><td>Suppression des artefacts statiques</td><td>§6.10</td></tr>
  <tr><td>Déformation issue de la fonction de forme de l’imagette (algorithme de Gauss-Newton par composition inverse, IC-GN), sélectionnée dans
      <b>Source de la déformation</b></td><td>§7</td></tr>
  <tr><td>muDIC</td><td>§8</td></tr>
  <tr><td>Comparaison des traitements sous-pixel et spatiaux</td><td>§9.3–§9.5</td></tr>
  <tr><td>Estimation temporelle pondérée par la corrélation</td><td>§17</td></tr>
  <tr><td>Mode d’incompressibilité</td><td>§18</td></tr>
</table>
<p>Le retour au mode standard masque ces commandes, et leurs valeurs n’influencent plus le calcul, l’affichage
ni l’exportation. La méthode d’analyse revient à ZNCC, avec <b>Estimation initiale incrémentale</b>. Aucune valeur n’est perdue\u00a0: les mêmes valeurs s’appliquent au retour en
mode laboratoire. Le mode d’analyse est un paramètre commun à toute l’application et n’est pas enregistré dans les préréglages ni dans les projets.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-2"></a>
<h2>2. Données d’entrée</h2>
<h3>2.1 Formats pris en charge</h3>
<ul>
  <li>Vidéos\u00a0: <code>.avi .mp4 .mov .mkv</code></li>
  <li>Séquences d’images\u00a0: fichiers portant les extensions <code>.tif .tiff .png .jpg .jpeg .bmp</code> placés directement dans un
      dossier. Les fichiers sont chargés dans l’ordre numérique naturel\u00a0; par exemple, frame2 précède frame10.</li>
  <li>TIFF multipage</li>
</ul>
<p>Dans ce manuel, le terme <b>image</b> désigne une image d’une vidéo, un fichier d’une séquence d’images ou une page d’un
TIFF multipage.</p>
<h3>2.2 Chargement des données</h3>
<p>Dans l’onglet <b>Entrée</b>, cliquez sur <b>Ouvrir une vidéo / TIFF</b> pour une vidéo ou un TIFF multipage et sur <b>Ouvrir un dossier d’images</b>
pour une séquence d’images. Vous pouvez aussi faire glisser des vidéos, des TIFF multipages, des dossiers d’images, des projets <code>.dicproj</code> et des fichiers JSON de préréglage d’analyse
sur la fenêtre principale.</p>
<p>Le type de données d’entrée détermine les valeurs de pixels utilisées pour l’analyse, comme indiqué ci-dessous.</p>
<table>
  <tr><th>Entrée</th><th>Valeurs utilisées pour l’analyse</th></tr>
  <tr><td>TIFF et PNG en entiers 16\u00a0bits, TIFF à entiers compactés sur 9–15\u00a0bits, TIFF à virgule flottante 32\u00a0bits</td><td>Valeurs enregistrées dans le fichier.</td></tr>
  <tr><td>TIFF à virgule flottante 64\u00a0bits</td><td>Valeurs arrondies en virgule flottante 32\u00a0bits.</td></tr>
  <tr><td>TIFF, PNG, JPEG, BMP 8\u00a0bits</td><td>Valeurs 8\u00a0bits.</td></tr>
  <tr><td>Vidéo</td><td>Lue en 8\u00a0bits.</td></tr>
</table>
<p>Les images en couleur sont converties en niveaux de gris avant l’appariement.</p>
<p>Pour analyser des images de 16\u00a0bits ou plus avec leurs valeurs d’origine, ne les convertissez pas en vidéo\u00a0; utilisez une séquence d’images TIFF ou PNG
ou un TIFF multipage.</p>
<p>L’image affichée à l’écran est construite séparément des valeurs utilisées pour l’analyse. Les images en entiers 16\u00a0bits et
à virgule flottante sont converties en 8\u00a0bits pour l’affichage avec une plage d’intensité commune à toutes les images. Cette plage est
appelée <b>plage d’affichage</b>. Une plage intégrée au fichier est prioritaire\u00a0; sinon, la plage du 1er au 99e centile
de la première image lue est utilisée.</p>
<p>Lorsqu’un TIFF à virgule flottante contient des valeurs non numériques (NaN) ou infinies, les valeurs NaN et l’infini négatif sont remplacés
par la limite inférieure de la plage d’affichage, et l’infini positif par sa limite supérieure. L’analyse se poursuit.</p>
<p>Dans l’un des cas ci-dessous, les données d’entrée en entiers 16\u00a0bits et à virgule flottante sont converties en 8\u00a0bits à l’aide de la plage d’affichage
et analysées sous cette forme au lieu de leurs valeurs d’origine.</p>
<ul>
  <li>La séquence d’images mélange des images de types de données différents, par exemple des images 8\u00a0bits et 16\u00a0bits.</li>
  <li><b>Référence personnalisée</b> utilise des images dont le type de données diffère de celui des images déformées.</li>
</ul>
<p>En mode laboratoire, la suppression des artefacts statiques applique la même conversion.</p>
<p>L’en-tête d’un fichier vidéo indique un nombre estimé d’images, qui peut dépasser le nombre d’images pouvant être
lues. Le tableau ci-dessous indique le traitement des résultats lorsque le nombre d’images lues diffère du nombre attendu ou lorsqu’une
image d’un autre type de données est rencontrée pendant une analyse.</p>
<table>
  <tr><th>Situation</th><th>Traitement des résultats</th></tr>
  <tr><td>Une vidéo fournit moins d’images que prévu</td><td>Si la plage ininterrompue depuis le début a produit
      au moins un résultat d’analyse, SHINARI-2D conserve ces résultats et affiche un avertissement.</td></tr>
  <tr><td>Une analyse CPU rencontre une image d’un autre type de données</td><td>L’analyse s’arrête avant cette image et
      conserve les résultats obtenus jusque-là avec un avertissement.</td></tr>
  <tr><td>Une analyse GPU rencontre une image d’un autre type de données</td><td>L’analyse se termine sans conserver
      les résultats.</td></tr>
  <tr><td>Aucun résultat d’analyse, ou nombre d’images différent du nombre attendu hors des cas ci-dessus</td><td>Échec.
      L’image de référence n’est pas comptée comme un résultat d’analyse.</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-3"></a>
<h2>3. Plage / échelle</h2>
<p>Dans le groupe <b>Plage / échelle</b> de l’onglet <b>Entrée</b>, définissez la plage d’images à analyser et les valeurs utilisées pour
la conversion du temps et des longueurs.</p>
<table>
  <tr><th>Élément</th><th>Description</th></tr>
  <tr><td><b>Début</b></td><td>Numéro de la première image à analyser. La numérotation commence à 0.</td></tr>
  <tr><td><b>Fin</b></td><td>Numéro qui délimite la fin de la plage. Cette image n’est pas incluse dans la plage\u00a0: <b>Début</b> 0 et
      <b>Fin</b> 10 sélectionnent les images 0–9. La valeur par défaut, <b>Jusqu’à la fin</b>, signifie jusqu’à la dernière image\u00a0; la valeur dans le
      champ de saisie est <code>-1</code>. Si vous saisissez un numéro inférieur ou égal à celui de <b>Début</b>, il est remplacé
      par le numéro qui suit celui de <b>Début</b>.</td></tr>
  <tr><td><b>Intervalle entre images</b></td><td>Intervalle entre les images analysées. Avec la valeur 1, toutes les images sont sélectionnées\u00a0; avec la valeur 2, une image sur deux.</td></tr>
  <tr><td><b>Fréquence d’images [fps]</b></td><td>Saisissez la fréquence d’images de l’enregistrement. Cette valeur est utilisée pour le temps affiché à la position de lecture, la
      vitesse 1× de la lecture et de l’exportation vidéo, ainsi que l’axe temporel du graphique de série temporelle. Le filtre passe-bas du
      filtre temporel nécessite une valeur positive. §16</td></tr>
  <tr><td><b>Échelle mm/px</b></td><td>Longueur de 1\u00a0px en mm. Une valeur positive ajoute le déplacement en mm aux
      valeurs affichées pour le point épinglé dans la barre d’état. Le déplacement dans le <b>CSV par imagette</b> reste en px.</td></tr>
</table>
<p>L’appariement n’utilise ni <b>Fréquence d’images [fps]</b> ni <b>Échelle mm/px</b>\u00a0; leur modification après l’analyse ne change donc pas les
résultats de l’appariement.</p>
<p>Sans référence personnalisée, la première image de la plage est l’image de référence\u00a0: la sélection de N images
produit donc N−1\u00a0images de résultats. Lorsque la référence personnalisée est activée, les N images sélectionnées produisent toutes des résultats, quelle que soit la
<b>Source</b> choisie. Le §4 décrit la référence personnalisée.</p>
<div class="tip">Pour des données d’entrée de plusieurs milliers d’images ou plus, examinez d’abord la tendance générale avec <b>Intervalle entre images</b> réglé
sur 10, puis analysez uniquement la partie nécessaire avec <b>Intervalle entre images</b> réglé sur 1.</div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-4"></a>
<h2>4. Construction d’une image de référence</h2>
<p>La CIN mesure le déplacement et la déformation de chaque image par rapport à une image de référence, qui définit un déplacement
nul. Par défaut, la première image de la plage est l’image de référence. L’activation de
<b>Référence personnalisée</b> dans le groupe <b>Image de référence</b> de l’onglet <b>Entrée</b> permet de construire l’image de référence
séparément des images déformées. Trois utilisations sont possibles.</p>
<ul>
  <li><b>Utiliser une image comme image de référence</b> — une image de l’état non déformé acquise séparément est utilisée
      telle quelle.</li>
  <li><b>Faire la moyenne de plusieurs images</b> — la moyenne de N images d’une éprouvette immobile augmente le rapport signal sur bruit (SNR)
      de l’image de référence. Si le bruit aléatoire de chaque image est indépendant et d’amplitude similaire, le SNR augmente d’un
      facteur théorique de <code>√N</code>. Cette utilisation convient aux images à faible SNR, comme les images de transmission aux rayons X.</li>
  <li><b>Utiliser des plages d’images distinctes pour l’image de référence et l’analyse</b> — dans un long enregistrement, la partie initiale, statique,
      fournit l’image de référence et la partie suivante, enregistrée pendant la déformation, est analysée. Définissez la plage d’images de
      l’analyse avec <b>Début</b> et <b>Fin</b> au §3, et celle de l’image de référence dans ce groupe. Par
      exemple, pour utiliser les images 1–49 comme référence, réglez <b>Début</b> sur 1 et <b>Fin</b> sur 50 dans ce groupe\u00a0; pour analyser les images 500–2\u00a0499, réglez <b>Début</b> sur 500 et <b>Fin</b> sur 2\u00a0500 au §3.</li>
</ul>
<table>
  <tr><th>Élément</th><th>Description</th></tr>
  <tr><td><b>Source</b></td><td>Origine de l’image de référence\u00a0: <b>Identique à l’entrée</b>, <b>Autre fichier</b> ou
      <b>Autre dossier</b>. Cliquez sur <b>Choisir la source</b> et sélectionnez une image, un TIFF ou une vidéo pour <b>Autre fichier</b>, et une
      séquence d’images dans les formats du §2.1 pour <b>Autre dossier</b>.</td></tr>
  <tr><td><b>Début</b> / <b>Fin</b> / <b>Intervalle entre images</b></td><td>Plage d’images de la <b>Source</b> utilisée pour l’image de référence.
      La numérotation fonctionne comme au §3. Par défaut, les 10 premières images sont utilisées. Plusieurs images sont moyennées\u00a0; une seule image est
      utilisée telle quelle.</td></tr>
  <tr><td><b>Prévisualiser</b></td><td>Affiche dans la vue l’image de référence construite avec les paramètres actuels.</td></tr>
</table>
<div class="warn">
L’image de référence doit avoir la même hauteur et la même largeur en pixels que les images déformées. Une différence de dimensions arrête
l’analyse dès le début avec une erreur.
</div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-5"></a>
<h2>5. Région d’intérêt (ROI)</h2>
<p>Pour analyser seulement une partie de l’image, définissez la ROI dans le groupe <b>Région d’intérêt (ROI)</b> de l’onglet <b>Entrée</b>.
Lorsque la case <b>Activer la ROI</b> n’est pas cochée, l’image entière est analysée.</p>
<ol>
  <li>Cochez <b>Activer la ROI</b>.</li>
  <li>Cliquez sur <b>Tracer un rectangle</b> et faites glisser le pointeur sur la vue. Vous pouvez aussi saisir les valeurs dans <b>X</b>, <b>Y</b>,
      <b>Largeur</b> et <b>Hauteur</b>. <b>Image entière</b> étend la ROI à toute l’image.</li>
</ol>
<p>Les points de mesure sont placés uniquement là où l’imagette entière tient dans la ROI de l’image de référence\u00a0; la
largeur et la hauteur de la ROI doivent donc être au moins égales à la taille de l’imagette. La zone de recherche n’est pas limitée par la ROI et est
tronquée aux bords de l’image.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>



<a name="sec-6"></a>
<h2>6. Paramètres CIN</h2>
<p>Le groupe <b>Paramètres CIN</b> de l’onglet <b>Analyse</b> regroupe les réglages de l’appariement des images et du calcul des déformations.
Dans un nouveau projet, les valeurs initiales sont ZNCC pour <b>Méthode d’analyse</b>, 21\u00a0px pour <b>Imagette</b>, 10\u00a0px pour <b>Pas de grille</b>
et 30\u00a0px pour <b>Zone de recherche</b>.</p>
<p>Par défaut, chaque image déformée est appariée avec la même image de référence. Ce mode est appelé
<b>référence fixe</b>. L’image de référence est celle construite avec <b>Référence personnalisée</b> lorsque cette option est activée,
et la première image de la plage d’images lorsqu’elle est désactivée.</p>
<p>Le §25 décrit <b>Unité de calcul</b> dans le même groupe, le §13.2 décrit <b>Mesure de déformation</b>, le §9.4 décrit
<b>Régulariser le déplacement</b> et <b>Longueur d’onde à 90\u00a0% [px]</b>, et le §6.8 décrit la taille VSG.</p>
<h3>6.1 Méthode d’analyse</h3>
<p>Choisissez la méthode d’appariement dans <b>Méthode d’analyse</b>. En mode standard, seul ZNCC est disponible.
En mode laboratoire, muDIC est également disponible.</p>
<table>
  <tr><th>Méthode</th><th>Utilisation</th><th>Points forts</th><th>Limites</th></tr>
  <tr><td>ZNCC</td><td>Usage général</td><td>Calcule rapidement et trouve les grands déplacements dans la zone de recherche.
      La méthode sous-pixel peut être <b>Ajustement parabolique</b>, <b>Ajustement gaussien</b> ou <b>IC-GN</b>. §7</td><td>Les résultats dépendent du réglage de la zone de recherche et
      de la qualité du motif.</td></tr>
  <tr><td>muDIC <b>[mode laboratoire uniquement]</b></td><td>Déplacement lisse sur tout le champ</td><td>Calcule un champ de déplacement continu
      à l’aide de B-splines.</td><td>Nécessite un calcul itératif et des réglages tels que le nombre de points de contrôle. §8</td></tr>
</table>

<h3>6.2 Taille de l’imagette</h3>
<p>La taille de l’imagette est la longueur du côté de la région carrée utilisée pour l’appariement à chaque point de mesure. Saisissez-la en pixels dans
<b>Imagette</b>. Si vous saisissez une valeur paire, elle est augmentée de 1 pour devenir impaire.</p>
<p>Une imagette plus petite capte mieux les variations locales, mais elle est plus sensible au bruit. Une imagette plus grande est moins sensible
au bruit, mais réduit la résolution spatiale nominale. À titre indicatif, choisissez une longueur de côté couvrant 3–5 taches du mouchetis.</p>

<h3>6.3 Analyse progressive <b>[mode laboratoire uniquement]</b></h3>
<p>L’analyse progressive trouve d’abord le déplacement de chaque point de mesure avec une grande imagette, puis effectue de nouvelles recherches
autour du même point avec des imagettes de plus en plus petites. Cette méthode à plusieurs passes, du grossier au fin, réduit les sauts vers des motifs similaires éloignés et
conserve le caractère local d’une petite imagette aux points où l’appariement réussit.</p>
<p>Activez <b>Utiliser l’analyse progressive</b> dans le groupe <b>Analyse progressive (mode laboratoire)</b> pour afficher trois champs de saisie.</p>
<table>
  <tr><th>Champ de saisie</th><th>Valeur par défaut</th><th>Signification</th></tr>
  <tr><td><b>Imagette initiale [px]</b></td><td>33</td><td>Taille de l’imagette à la première étape. Utilisez une valeur impaire supérieure à la
      valeur d’<b>Imagette</b>.</td></tr>
  <tr><td><b>Pas de réduction [px] (pair)</b></td><td>4</td><td>Diminution de la taille de l’imagette à chaque étape.</td></tr>
  <tr><td><b>Rayons de recherche locale</b></td><td>4, 8 et 12\u00a0px</td><td>À partir de la deuxième étape, rayons de recherche autour
      de la position obtenue à l’étape précédente. La recherche passe au rayon suivant lorsque le pic de corrélation se trouve sur le
      bord de la zone explorée. Saisissez les valeurs par ordre croissant à partir du haut et veillez à ce que la plus grande ne dépasse pas la valeur de
      <b>Zone de recherche</b>.</td></tr>
</table>
<p>L’appariement commence avec l’imagette initiale, qui diminue du pas de réduction à chaque étape jusqu’à atteindre la valeur d’<b>Imagette</b>,
appelée taille cible.</p>
<p>L’analyse progressive nécessite ZNCC avec une référence fixe et ne peut pas être associée à la prédiction du mouvement global.
Son association avec <b>Estimation initiale incrémentale</b> est décrite au §6.7. Le §25 donne les conditions d’exécution sur GPU.</p>
<p>Le résultat à chaque point de mesure dépend de l’étape jusqu’à laquelle l’appariement a réussi.</p>
<table>
  <tr><th>Résultat de l’appariement</th><th>Résultat utilisé</th></tr>
  <tr><td>Réussite jusqu’à la taille cible</td><td>Résultat à la taille cible.</td></tr>
  <tr><td>Échec à une étape ultérieure</td><td>Résultat de la dernière étape réussie, obtenu avec une imagette plus grande. Le caractère local du résultat en ce point
      dépend de la taille de l’imagette retenue.</td></tr>
  <tr><td>Échec à la première étape</td><td>Analyse ordinaire à la taille cible.</td></tr>
</table>
<p>Avec IC-GN, réglez <b>Source de la déformation</b> sur <b>Champ de déplacement</b>. Si <b>Fonction de forme de l’imagette</b> est sélectionnée, l’analyse ne
 démarre pas.</p>
<p>Pour voir la taille d’imagette réellement utilisée, survolez un point de mesure dans la vue après l’analyse. La barre d’état
indique la taille.</p>

<h3>6.4 Pas de grille</h3>
<p>Le pas de grille est la distance entre les centres de deux imagettes voisines. Saisissez-le en pixels dans <b>Pas de grille</b>.
Une valeur plus petite produit une grille plus dense et augmente le coût de calcul. Choisissez la valeur selon la taille de l’image et le temps
d’analyse acceptable.</p>

<h3>6.5 Zone de recherche</h3>
<p>La zone de recherche est définie par le rayon exploré à partir du centre de recherche, dans chacune des directions x et y. Saisissez-le en pixels dans
<b>Zone de recherche</b>. Le centre de recherche dépend du mode de référence.</p>
<table>
  <tr><th>Mode de référence</th><th>Centre de recherche</th><th>Déplacement à couvrir</th></tr>
  <tr><td>Référence fixe, estimation initiale incrémentale désactivée (mode laboratoire)</td><td>Position initiale</td><td>Plus grand déplacement entre l’image de référence et une image
      déformée quelconque</td></tr>
  <tr><td>Estimation initiale incrémentale activée (mode standard ou laboratoire)</td><td>Position trouvée dans l’image déformée précédente</td><td>Plus grand
      déplacement entre deux images déformées consécutives, et déplacement entre l’image de référence et la première
      image déformée</td></tr>
</table>
<p>Réglez <b>Zone de recherche</b> à une valeur supérieure au déplacement indiqué dans le tableau. Lorsque l’<b>Intervalle entre images</b> est supérieur ou égal à 2, les images
déformées consécutives sont espacées d’autant d’images\u00a0; tenez donc compte du mouvement pendant cet intervalle.</p>
<p>Si la zone de recherche est trop petite, les points dont le pic de corrélation se trouve sur son bord prennent une valeur manquante
(NaN), et les points appariés avec un autre motif à l’intérieur de la zone reçoivent un déplacement erroné. Si elle est trop grande,
l’analyse ralentit et les appariements erronés augmentent.</p>
<p>Avec <b>Estimation initiale incrémentale</b>, le centre de recherche se déplace avec le point\u00a0: le suivi continue donc même lorsque le déplacement cumulé
dépasse la zone de recherche.</p>
<p>En mode laboratoire, la corrélation incrémentale utilise le même centre de recherche et le même déplacement à couvrir que l’option <b>Estimation
initiale incrémentale</b>. Lorsque la prédiction du mouvement global est activée, le centre de recherche d’une référence fixe ou de la
corrélation incrémentale est la position prédite à partir du mouvement global, et la zone de recherche doit couvrir l’écart par rapport à cette
prédiction. Avec <b>Estimation initiale incrémentale</b>, la prédiction n’est utilisée qu’aux points sans solution
précédente, comme l’indique le §6.7.</p>

<h3>6.6 Corrélation incrémentale et prédiction du mouvement global <b>[mode laboratoire uniquement]</b></h3>
<p>La <b>Corrélation incrémentale</b> met à jour l’image de référence à chaque image déformée. Lorsque <b>Corrélation incrémentale</b>
est activée, chaque image déformée est appariée avec l’image déformée précédente et les déplacements sont additionnés. Ce mode
suit des déformations plus importantes qu’une référence fixe, mais les erreurs d’appariement s’accumulent aussi au fil du temps.</p>
<p>Avec ZNCC, l’activation de <b>Corrélation incrémentale</b> ne laisse qu’<b>IC-GN</b> comme choix dans <b>Méthode</b> du groupe <b>Affinement sous-pixel</b>.
La corrélation incrémentale et <b>Estimation initiale incrémentale</b> ne peuvent pas être utilisées ensemble. Comme la mise à jour de la référence
cumule les erreurs, il vaut mieux suivre les grandes déformations avec <b>Estimation initiale incrémentale</b>, décrite au §6.7.</p>
<p>Avec ZNCC, la corrélation incrémentale attribue une valeur manquante à un point lorsque son mouvement d’une image à la suivante diffère de celui
des points de mesure voisins\u00a0; le §6.7 donne le critère. Un point qui a pris une valeur manquante la conserve dans toutes
les images suivantes.</p>
<p>La <b>Prédiction du mouvement global</b> estime le centre de recherche de chaque point de mesure à partir du mouvement de l’ensemble de
l’image. Lorsque <b>Prédiction du mouvement global</b> est activée, les motifs dans la ROI sont suivis entre les images et les centres de recherche
suivent leur translation, leur rotation et leur changement d’échelle uniforme. La prédiction du mouvement global n’est pas disponible avec muDIC.</p>
<p>La prédiction du mouvement global peut être associée à une référence fixe, à la corrélation incrémentale ou à <b>Estimation initiale
incrémentale</b>, et l’appariement utilise l’image de référence du mode sélectionné. Le déplacement exporté est la position actuelle obtenue par appariement
moins la position initiale\u00a0; il comprend donc le mouvement de l’ensemble de l’image.</p>
<p>Le §7 décrit le traitement de <b>Fonction de forme de l’imagette</b> lorsque la corrélation incrémentale ou la prédiction du mouvement global est activée.</p>

<h3>6.7 Estimation initiale incrémentale</h3>
<p><b>Estimation initiale incrémentale</b> permet de suivre les grandes déformations et les grands déplacements. Le mode standard l’utilise toujours. En mode laboratoire,
cette option est activée par défaut et peut être désactivée. La première image de la plage, ou la référence personnalisée créée au §4, sert de référence pour toute la séquence. L’appariement de chaque point commence à partir de sa solution dans l’image déformée précédente. Comme l’image de référence n’est jamais mise à jour, les erreurs d’appariement ne s’accumulent pas à chaque mise à jour. Cette option
fonctionne avec ZNCC et toute méthode sous-pixel.</p>
<p>Avec <b>IC-GN</b>, le déplacement et les gradients de déplacement (rotation et allongement) de l’image déformée précédente servent
d’estimation initiale, et le point est apparié sans recherche au pixel entier. La zone de recherche autour de la position précédente n’est
explorée à nouveau que lorsque l’appariement est rejeté, qu’il s’éloigne de l’estimation initiale de plus que la zone de recherche,
ou que son coefficient de corrélation est inférieur d’au moins 0,05 à celui du point et des points voisins dans l’image déformée
précédente\u00a0; l’appariement de plus forte corrélation est conservé. Avec
<b>Ajustement parabolique</b> et <b>Ajustement gaussien</b>, la recherche est centrée sur la position trouvée dans l’image déformée précédente. La
déformation n’est pas reprise\u00a0; suivez donc les grandes rotations ou les grands allongements avec <b>IC-GN</b>.</p>
<p>La première image déformée n’a pas de solution précédente\u00a0: la recherche est donc centrée sur la position initiale, comme avec une
référence fixe. La zone de recherche doit donc aussi couvrir le déplacement entre l’image de référence et la première image
déformée. Pour un point qui avait une valeur manquante dans l’image déformée précédente, l’estimation initiale est prédite à partir des
solutions des points voisins appariés dans cette image. Sans de tels voisins, le point repart de sa dernière solution\u00a0; sans l’une ni
l’autre, la recherche est centrée sur la position initiale. Lorsque la prédiction du mouvement global est activée, la position prédite
remplace la position initiale.</p>
<p>Comme dans le tableau du §6.5, réglez <b>Zone de recherche</b> à une valeur supérieure au plus grand déplacement entre deux
images déformées consécutives. Les images déformées sont analysées dans l’ordre\u00a0: contrairement au cas d’une référence fixe, plusieurs images ne sont donc pas analysées en parallèle. Cette
option est aussi disponible sur GPU.</p>
<p><b>Sauts incompatibles avec les points voisins</b>\u00a0: même une valeur de corrélation élevée peut appartenir à un autre motif\u00a0; le
mouvement de chaque point est donc comparé à celui de son voisinage. Un point a effectué un saut lorsque son mouvement depuis l’image
déformée précédente s’écarte, selon x ou y, du mouvement médian des points de mesure voisins d’une quantité supérieure à une limite. Cette
limite est la plus petite des deux valeurs suivantes\u00a0: le pas de grille et la partie entière de la moitié de la taille de l’imagette.</p>
<p>Avec <b>IC-GN</b>, les points considérés comme ayant effectué un saut et les points dont l’appariement a échoué sont appariés à nouveau à
partir des solutions des points voisins appariés, et le résultat n’est accepté qu’à moins de 2\u00a0px de la prédiction. Un point
apparié qui s’écarte de plus de 1\u00a0px, en x ou en y, de la position prédite par les points voisins est lui aussi apparié à nouveau
à partir de cette prédiction, et l’appariement de plus forte corrélation est conservé. Avec <b>Ajustement
parabolique</b> et <b>Ajustement gaussien</b>, un point considéré comme ayant effectué un saut est à nouveau apparié près de la position prédite
à partir du mouvement des points voisins. Un point qui ne peut toujours pas être accepté prend une valeur manquante dans cette image, et
l’appariement reprend à partir des solutions voisines dans l’image suivante. Lorsque deux rangées de points ou plus sautent ensemble dans la
même direction, ce contrôle ne les détecte pas.</p>
<p><b>Association avec l’analyse progressive</b>\u00a0: en mode laboratoire, lorsque l’analyse progressive du §6.3 est activée, avec
<b>IC-GN</b>, chaque point de mesure est apparié selon la procédure de l’analyse progressive dans chaque image déformée, puis affiné par
<b>IC-GN</b>. Pour un point qui a une solution précédente, l’imagette de référence de chaque étape est déformée par les gradients de
déplacement repris (rotation et allongement) avant la comparaison. <b>IC-GN</b> sur l’imagette de la dernière étape réussie part aussi
des gradients de déplacement repris, et son résultat devient la valeur du point. Un point dont la première étape échoue (près du bord de
l’image, par exemple) est apparié comme avec l’<b>Estimation initiale incrémentale</b> seule.</p>
<p>Avec <b>Ajustement parabolique</b> et <b>Ajustement gaussien</b>, la recherche à partir de la solution précédente reste effectuée à
la taille du champ <b>Imagette</b>, et seuls les points sans solution précédente (par exemple dans la première image déformée) et les
points dont la recherche a échoué sont appariés selon la procédure de l’analyse progressive. Dans les deux cas, la recherche est centrée
sur la position précédente ou sur la position prédite à partir des points voisins (la position initiale pour les points sans solution
précédente), et la zone de recherche garde le même sens. Le contrôle des sauts et les nouveaux appariements décrits ci-dessus sont
effectués à la taille cible.</p>
<p>Avec <b>IC-GN</b>, un contrôle supplémentaire suit. Une solution dont le déplacement depuis la solution du point dans l’image
déformée précédente diffère de plus de 2\u00a0px (sur l’un ou l’autre axe) de celui des points voisins, ainsi que la solution d’un point
qui avait une valeur manquante dans l’image déformée précédente, ne sont conservées que si au moins trois points voisins suivis sans
interruption et dont le coefficient de corrélation est élevé (au plus 0,1 sous la médiane de l’image) prédisent une position à moins de
2\u00a0px de cette solution\u00a0; sinon, le point prend une valeur manquante. Dans la première image déformée, un point ne prend une
valeur manquante que si au moins trois points voisins dont le coefficient de corrélation est élevé prédisent une position à plus de
2\u00a0px de sa solution. Ce contrôle évite que des points situés dans des zones peu texturées ou répétitives (par exemple une zone
sombre au bord de l’éprouvette) passent à une autre position tout en restant déclarés valides. Avec <b>IC-GN</b>, cette combinaison est
plus lente qu’avec l’<b>Estimation initiale incrémentale</b> seule. Le §25 donne les conditions d’exécution sur GPU.</p>

<h3>6.8 Taille VSG et lissage du déplacement σ</h3>
<p>La déformation est obtenue par dérivation numérique du champ de déplacement. La dérivation amplifie donc le bruit aléatoire
du déplacement de chaque imagette, et ce bruit apparaît sous forme de marbrures dans le champ de déformation. L’écart type du
bruit de déformation peut être estimé par <code>σ_ε = σ_u/(√2·step)</code>, où <code>σ_u</code> est l’écart type du
bruit de déplacement et <code>step</code> est le pas de grille. Cette estimation s’applique à une grille uniforme sans valeurs manquantes,
avec des erreurs indépendantes de même écart type.</p>
<h4>Taille VSG</h4>
<p>La <b>taille VSG</b> est une estimation de la largeur de la zone de l’image utilisée pour calculer une valeur de déformation, c’est-à-dire la taille de la
jauge de déformation virtuelle (VSG). Elle est affichée dans la partie inférieure du groupe <b>Paramètres CIN</b> et varie avec la
fenêtre de déformation et le lissage du déplacement σ. Le mode standard utilise σ = 0.</p>
<p>Pour les points intérieurs de la grille, la taille VSG est estimée par
<code>taille d’imagette + [max(N, 3) − 1 + 2r] × pas de grille</code>. N est la fenêtre de déformation et r est le nombre de points de grille que
le filtre gaussien de lissage utilise de chaque côté\u00a0; ainsi r = 0 pour σ = 0. Par exemple, une imagette de 21\u00a0px, un pas de grille de 10\u00a0px,
une fenêtre de 1 et σ = 0 donnent 41\u00a0px. La taille VSG est calculée à partir des réglages et est une grandeur distincte de
la résolution spatiale effective.</p>
<p>Le libellé décrit les résultats affichés ou, avant l’analyse, les paramètres sélectionnés.</p>
<table>
  <tr><th>Libellé</th><th>Condition</th></tr>
  <tr><td>Taille VSG\u00a0: ~…\u00a0px</td><td><b>Source de la déformation</b> est <b>Champ de déplacement</b> (réglage par défaut) et <b>Régulariser le déplacement</b> est désactivé. … est la valeur donnée par la formule ci-dessus.</td></tr>
  <tr><td>Taille VSG\u00a0: toute la ROI</td><td><b>Source de la déformation</b> est <b>Champ de déplacement</b> (réglage par défaut) et <b>Régulariser le déplacement</b> est activé. La régularisation peut affecter toute la ROI\u00a0;
      la formule locale ne la décrit donc pas.</td></tr>
  <tr><td>Taille VSG\u00a0: ~…\u00a0px <b>[mode laboratoire uniquement]</b></td><td><b>Source de la déformation</b> est <b>Fonction de forme de l’imagette</b>. … est la taille de l’imagette, même si <b>Régulariser le déplacement</b> est activé, car la régularisation ne s’applique pas à ce résultat.</td></tr>
  <tr><td>Taille VSG\u00a0: non locale <b>[mode laboratoire uniquement]</b></td><td>La méthode d’analyse est muDIC.</td></tr>
</table>
<h4>Lissage du déplacement σ <b>[mode laboratoire uniquement]</b></h4>
<p><b>Lissage du déplacement σ</b> atténue les marbrures du champ de déformation en appliquant un filtre gaussien au champ de déplacement
avant la dérivation. Une valeur de 0 signifie l’absence de lissage. L’unité est le pas de grille\u00a0; l’écart type de la gaussienne
dans l’image est donc <code>σ × pas de grille</code> en px. Le filtre utilise r points de grille de chaque côté, où r vaut environ 4σ\u00a0;
σ = 1 donne r = 4. Les résultats dont la <b>Source de la déformation</b> est <b>Fonction de forme de l’imagette</b> n’utilisent pas σ.</p>
<p>Selon l’apparence du champ de déformation, essayez les solutions ci-dessous et comparez les résultats.</p>
<table>
  <tr><th>Apparence</th><th>Solution</th></tr>
  <tr><td>Marbrures dues au bruit aléatoire</td><td><b>Lissage du déplacement σ</b></td></tr>
  <tr><td>Bandes périodiques</td><td><b>Ajustement gaussien</b> comme méthode sous-pixel. §7</td></tr>
  <tr><td>Valeurs aberrantes dues aux sauts</td><td><b>Post-traitement / correction</b>. §15</td></tr>
</table>
<p>σ peut estomper les bandes ou les sauts, mais ne transforme pas un appariement erroné en valeur correcte.</p>
<p>Choisissez σ comme suit.</p>
<ol>
  <li>Dans le résultat avec σ = 0, vérifiez le niveau de bruit et l’amplitude du déplacement ou de la déformation à préserver.</li>
  <li>Essayez des valeurs positives par ordre croissant.</li>
  <li>Choisissez la valeur qui réduit le bruit tout en préservant l’amplitude et la structure locale requises.</li>
</ol>
<p>Modifier la valeur de <b>Lissage du déplacement σ</b> après une analyse recalcule la déformation à partir des déplacements déjà trouvés\u00a0; il n’est donc
pas nécessaire de relancer l’analyse.</p>

<h3>6.9 Fenêtre de déformation N×N</h3>
<p><b>Fenêtre de déformation N×N</b> définit, sous forme d’une valeur impaire, le nombre de points de grille le long de chaque côté de la fenêtre utilisée pour calculer la déformation à partir du
champ de déplacement. Une valeur paire est augmentée de 1.</p>
<p>La valeur par défaut, 1, s’affiche sous la forme <b>1 (diff.)</b> et calcule la déformation par différences centrées entre les deux points de grille
voisins. Les points les plus extérieurs de la grille utilisent des différences décentrées. Avec une valeur impaire supérieure ou égale à 3, un plan
<code>a0 + a1·ξ + a2·η</code> est ajusté par moindres carrés aux déplacements dans la fenêtre N×N autour de chaque point de grille, et
la déformation selon la mesure choisie dans <b>Mesure de déformation</b> est calculée à partir des gradients du plan. Ici, <code>ξ</code> et
<code>η</code> sont les écarts selon x et y par rapport au point de grille situé au centre de la fenêtre. L’ajustement du plan moyenne le
gradient de déplacement sur la fenêtre.</p>
<ul>
  <li><b>Réduction du bruit</b>\u00a0: sous les hypothèses de la formule du §6.8, un ajustement de plan 5×5 réduit l’écart type de
      l’erreur de déformation à un cinquième de la valeur obtenue par différences centrées <code>σ_u/(√2·step)</code>. Dans les images réelles, les erreurs des
      imagettes qui se chevauchent sont corrélées\u00a0; la réduction réelle diffère donc de cette valeur.</li>
  <li><b>Tolérance aux valeurs manquantes</b>\u00a0: l’ajustement utilise uniquement les points valides dans la fenêtre, de sorte que les valeurs manquantes se propagent moins
      qu’avec les différences centrées. La déformation est calculée même lorsque la valeur du point au centre de la fenêtre est manquante. Si le nombre de
      points valides est insuffisant, la déformation en ce point est manquante.</li>
  <li><b>Application de la fenêtre</b>\u00a0: la même fenêtre est utilisée pour la déformation calculée à partir des résultats bruts, des résultats corrigés et des résultats après le
      filtre temporel. Les résultats dont la <b>Source de la déformation</b> est <b>Fonction de forme de l’imagette</b> n’utilisent pas la fenêtre.</li>
  <li><b>Compromis</b>\u00a0: une fenêtre plus grande atténue les détails fins de la déformation. Les fenêtres 1 et 3 ont la même taille VSG mais utilisent
      des points et des poids différents. Choisissez une fenêtre qui conserve l’amplitude et la structure locale requises.</li>
</ul>
<p>Modifier la fenêtre après une analyse ne nécessite pas de relancer l’analyse.</p>

<h3>6.10 Suppression des artefacts statiques <b>[mode laboratoire uniquement]</b></h3>
<p>La suppression des artefacts statiques estime, à partir des données d’entrée, les salissures fixes par rapport à la caméra et les irrégularités de luminosité, puis les retire des
images avant l’analyse. Lorsque <b>Suppression des artefacts statiques</b> est activée dans le groupe <b>Paramètres CIN</b>, les déplacements des
points de mesure affectés sont également corrigés après l’analyse. Cette option est désactivée par défaut.</p>
<p>Si la composante fixe estimée contient une partie du motif de l’éprouvette, le déplacement mesuré change également. Comparez les résultats avec
et sans suppression des artefacts statiques.</p>
<p>Les éléments candidats à la suppression considérés comme se déplaçant avec l’éprouvette ne sont pas supprimés. Cette décision nécessite 23\u00a0images autres que
l’image de référence\u00a0; aucun élément candidat n’est donc supprimé si la plage contient moins de 24\u00a0images. Si l’estimation échoue,
l’analyse continue sans suppression des artefacts statiques.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-7"></a>
<h2>7. Affinement sous-pixel</h2>
<p>ZNCC trouve le pic de corrélation au pixel entier le plus proche. L’affinement sous-pixel localise ce pic avec une précision inférieure au pixel.
Choisissez la méthode dans <b>Méthode</b> du groupe <b>Affinement sous-pixel</b>. La valeur par défaut est
<b>Ajustement parabolique</b>.</p>
<table>
  <tr><th>Méthode</th><th>Description</th><th>Quand l’utiliser</th></tr>
  <tr><td><b>Ajustement parabolique</b></td>
    <td>Ajuste une parabole aux valeurs de corrélation autour du pic. Lorsque le pic de corrélation est plus pointu qu’une parabole,
    l’estimation est systématiquement biaisée vers les valeurs correspondant aux pixels entiers. Ce biais est appelé <b>peak-locking</b>.</td>
    <td>À utiliser en cas de doute.</td></tr>
  <tr><td><b>Ajustement gaussien</b></td>
    <td>Ajuste une parabole à <code>log(corrélation)</code>, ce qui équivaut à ajuster une gaussienne. Lorsque
    le pic de corrélation est proche d’une gaussienne, le peak-locking diminue.</td>
    <td>À utiliser lorsque des bandes périodiques apparaissent dans le champ de déformation.</td></tr>
  <tr><td><b>IC-GN</b></td>
    <td>Détermine de manière itérative la translation, l’étirement, le cisaillement et la rotation de l’imagette. Avec l’estimation initiale incrémentale, l’appariement part de la solution précédente lorsqu’elle est disponible. Sur la première image déformée, la position initiale est donnée par le pic au pixel entier, comme décrit au §6.7. Lorsque <b>Fonction de forme</b> est sur <b>Ordre 2</b>, détermine aussi la courbure de la déformation dans
    l’imagette. Apparie directement l’imagette avec l’image déformée, interpolée aux positions sous-pixel. Les
    itérations rendent cette méthode plus lente qu’<b>Ajustement parabolique</b> et <b>Ajustement gaussien</b>.</td>
    <td>À utiliser lorsque les imagettes sautent sur des images bruitées ou sur des éprouvettes au motif peu marqué.</td></tr>
</table>
<p><b>IC-GN</b> trouve la déformation qui minimise la somme des écarts quadratiques centrée normalisée (ZNSSD). ZNSSD
annule les variations de luminosité et de contraste uniformes sur l’imagette.</p>
<p><b>IC-GN</b> <b>rejette</b> un appariement si son coefficient de corrélation final est inférieur à 0,50. Même à 0,50 ou plus, il rejette un appariement dont la déformation reproduit une partie de l’imagette en miroir, ainsi qu’un appariement qui s’est déplacé de plus de 3 px, en x ou en y, depuis la position au pixel entier trouvée par la recherche (en analyse progressive, depuis la position appariée à la dernière étape). Le premier cas ne se produit pas dans une déformation réelle ; le second désigne une autre position que celle choisie par la recherche. En l’absence d’appariement accepté, le déplacement du point est manquant.
En mode laboratoire, si l’analyse progressive est activée et l’<b>Estimation initiale incrémentale</b> désactivée, le rejet de l’affinement IC-GN final laisse en place le résultat de la dernière étape réussie.
L’option <b>Appliquer la correction</b> décrite au §15 permet d’estimer un déplacement manquant lorsque des valeurs voisines sont utilisables.</p>
<p><b>Reconnaître le peak-locking</b>\u00a0: si le champ de déplacement paraît lisse mais que le champ de déformation présente des bandes périodiques
faciles à confondre avec une distribution de contraintes, suspectez un effet de peak-locking. Réglez <b>Méthode</b> sur <b>Ajustement gaussien</b>, relancez
l’analyse et vérifiez si les bandes diminuent. Le peak-locking est plus faible lorsque les taches du mouchetis mesurent quelques pixels de diamètre
et sont modérément floues.</p>
<p><b>Lorsque les imagettes sautent</b>\u00a0: lorsque le bruit détruit le pic de corrélation, l’appariement passe à un autre motif et
produit un déplacement erroné important. Essayez les étapes suivantes dans l’ordre.</p>
<ol>
    <li>Construisez l’image de référence par moyennage, comme décrit au §4, pour augmenter le rapport signal sur bruit.</li>
    <li>Augmentez le rapport signal sur bruit des images analysées avec <b>Moyenne temporelle</b> ou <b>Flou gaussien</b> au §23. Pour les images de
        transmission aux rayons X, <b>Transformation logarithmique (Beer-Lambert)</b> est également disponible.</li>
    <li>Si les sauts persistent, réglez <b>Méthode</b> sur <b>IC-GN</b> et comparez les résultats.</li>
</ol>

<h4>Interpolation IC-GN</h4>
<p><b>Interpolation IC-GN</b> sélectionne la manière dont <b>IC-GN</b> interpole l’image déformée aux positions sous-pixel. La valeur
par défaut, <b>bspline5</b>, utilise une interpolation B-spline de degré 5 (quintique)\u00a0; <b>bspline3</b> utilise une interpolation B-spline de degré 3 (cubique). Le meilleur choix
dépend des images et de la déformation\u00a0; comparez donc les résultats et le temps de traitement sur une courte
séquence d’images.</p>
<p>Lors d’une recherche ordinaire à référence fixe avec l’interpolation <b>bspline5</b>, si l’appariement à partir du meilleur pic au pixel entier réussit et que les deux meilleurs pics ont des corrélations proches,
IC-GN compare jusqu’à trois pics distincts. Il ne change de pic que si la corrélation après affinement est élevée et le gain suffisant.
En mode standard, cette comparaison s’applique à la première image déformée et aux points qui nécessitent une nouvelle recherche au pixel entier. Elle s’applique aussi en mode laboratoire lors d’une recherche ordinaire à référence fixe avec l’estimation initiale incrémentale désactivée.</p>

<h4>Fonction de forme</h4>
<p><b>Fonction de forme</b> sélectionne l’ordre de l’expression par laquelle <b>IC-GN</b> décrit la déformation
dans l’imagette. La valeur par défaut est <b>Ordre 1</b>.</p>
<table>
  <tr><th>Élément</th><th>Description</th></tr>
  <tr><td><b>Ordre 1</b></td><td>Décrit le déplacement dans l’imagette par une expression du premier ordre
      (translation, étirement, cisaillement et rotation). Lorsque la déformation se courbe dans l’imagette, la courbure
      est moyennée.</td></tr>
  <tr><td><b>Ordre 2</b></td><td>Permet au gradient du déplacement de varier dans l’imagette. Essayez cet ordre lorsqu’une grande imagette atténue une déformation localisée ou de courte longueur d’onde. Le nombre d’inconnues passe de 6 à 12 et le calcul prend plus de temps.</td></tr>
</table>
<p>Utilisez le premier ordre pour une translation, une rotation ou une déformation uniforme. Lors d’essais sur CPU reproduisant ces mouvements avec l’estimation initiale incrémentale, l’erreur sur le déplacement au second ordre atteignait environ 1,9 fois celle du premier ordre à taille d’imagette égale (33 à 57\u00a0px). Pour une déformation localisée, comparez les deux ordres sur une courte séquence en examinant l’amplitude de la déformation et la dispersion du déplacement dans une région immobile. Avec de petites imagettes, comparez aussi le nombre de déplacements manquants et vérifiez si des points suivis passent sur un autre motif.</p>
<p>La fonction du second ordre peut décrire la courbure dans l’imagette, mais son erreur due au bruit est plus grande\u00a0; elle n’est donc plus précise que le premier ordre qu’avec de grandes imagettes. Lors d’essais sur des images synthétiques présentant une déformation localisée ou de courte longueur d’onde, comparées à taille d’imagette égale, le premier ordre était plus précis dans toutes les conditions à 9\u00a0px et le second ordre dans toutes les conditions à partir de 41\u00a0px. Sur une séquence d’images radiographiques réelles, 5 à 10\u00a0% des appariements du second ordre avec des imagettes de 17\u00a0px ont été rejetés parce que leur déformation reproduisait une partie de l’imagette en miroir. En revanche, une imagette plus grande augmente aussi la taille VSG décrite au §6.8 et réduit la résolution spatiale. Pour résoudre une déformation fine, utilisez une petite imagette avec le premier ordre.</p>

<h4>Source de la déformation <b>[mode laboratoire uniquement]</b></h4>
<p>Lorsque <b>Méthode</b> est <b>IC-GN</b>, <b>Source de la déformation</b> sélectionne la manière d’obtenir la déformation. La valeur par défaut
est <b>Champ de déplacement</b>.</p>
<table>
  <tr><th>Élément</th><th>Description</th></tr>
  <tr><td><b>Champ de déplacement</b></td><td>Dérive le champ de déplacement sur la grille pour obtenir la déformation.</td></tr>
  <tr><td><b>Fonction de forme de l’imagette</b></td><td>Utilise les gradients de déplacement <code>du/dx</code>, <code>du/dy</code>,
      <code>dv/dx</code> et <code>dv/dy</code> qu’<b>IC-GN</b> a déterminés dans chaque imagette. Avec une
      fonction de forme d’<b>Ordre 2</b>, les gradients de déplacement au centre de l’imagette sont utilisés. La taille VSG
      est égale à la taille de l’imagette. Comme le champ de déplacement n’est pas dérivé, <b>Lissage du déplacement σ</b>,
      <b>Fenêtre de déformation N×N</b> et <b>Régulariser le déplacement</b> ne sont pas appliqués à ce résultat.</td></tr>
  <tr><td>Conditions d’application de <b>Fonction de forme de l’imagette</b></td><td>À référence fixe, si l’<b>Estimation initiale incrémentale</b> est activée, les gradients de l’imagette sont utilisés avec ou sans prédiction du mouvement global.
      Si l’estimation initiale incrémentale est désactivée, ces gradients sont utilisés lorsque la prédiction du mouvement global est elle aussi désactivée.
      Avec la corrélation incrémentale ou la prédiction du mouvement global seule, la déformation est calculée à partir du champ de déplacement.
      L’analyse progressive ne démarre pas si <b>Fonction de forme de l’imagette</b> est sélectionnée.</td></tr>
  <tr><td>Modification de la mesure de déformation</td><td>La déformation est recalculée avec la source de la déformation utilisée pendant
      l’analyse. La nouvelle source s’applique à l’analyse suivante.</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-8"></a>
<h2>8. Paramètres muDIC <b>[mode laboratoire uniquement]</b></h2>
<p>muDIC est une méthode d’analyse qui ajuste un champ de déplacement B-spline lisse sur tout le champ de vue. Installez
muDIC comme suit avant de l’utiliser. Sélectionner muDIC dans <b>Méthode d’analyse</b> affiche le groupe <b>muDIC</b>.</p>

<h4>Installation</h4>
<ol>
  <li>Ouvrez PowerShell dans le dossier SHINARI-2D qui contient <code>requirements-mudic.txt</code>.</li>
  <li>Exécutez la commande ci-dessous.<br>
      <code>&amp; "$env:LOCALAPPDATA\\SHINARI-2D\\venv\\Scripts\\python.exe" -m pip install -r .\\requirements-mudic.txt</code></li>
  <li>Redémarrez SHINARI-2D.</li>
</ol>
<p>Après l’installation, la barre d’état affiche «\u00a0Moteur\u00a0: muDIC disponible\u00a0» lorsque muDIC est sélectionné dans
<b>Méthode d’analyse</b>.</p>

<h4>Réglages</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Description</th></tr>
  <tr><td><b>Points de contrôle X</b>, <b>Points de contrôle Y</b></td><td>Nombres de points de contrôle de la B-spline. La valeur par défaut est
      10. Les deux valeurs doivent être au moins égales à la valeur de <b>Degré de la B-spline</b> plus 1. Avec n points de contrôle et un degré p, le nombre de
      segments actifs est n − p.</td></tr>
  <tr><td><b>Degré de la B-spline</b></td><td>Degré de la base B-spline. La valeur par défaut est 3. Une valeur plus élevée donne un champ de
      déplacement plus lisse et augmente les oscillations aux bords ainsi que le coût de calcul.</td></tr>
  <tr><td><b>Points d’évaluation par axe</b></td><td>Nombre de points le long de chaque axe de la ROI auxquels le déplacement
      et la déformation sont obtenus. La valeur par défaut est 21. Un plus grand nombre de points produit des résultats plus denses et augmente le coût de calcul.</td></tr>
  <tr><td><b>Tolérance de convergence</b></td><td>L’itération se termine lorsque la variation devient inférieure à cette valeur. La valeur par défaut
      est 0,000001. Une valeur plus petite est plus stricte et augmente le temps de calcul.</td></tr>
  <tr><td><b>Itérations max.</b></td><td>Nombre maximal d’itérations pour une image. La valeur par défaut est 40. L’augmenter facilite
      la convergence et augmente le temps de calcul.</td></tr>
</table>
<p>Lorsque <b>Corrélation incrémentale</b> est activée, le maillage suit la déformation, et les points sont suivis au-delà de la ROI initiale
tant qu’ils restent dans l’image. L’analyse s’arrête si un point de contrôle du maillage sort de l’image ou si le maillage déformé n’est plus
valide.</p>
<p>Les résultats muDIC ne comportent pas de valeurs de corrélation par point. Les croix sont donc tracées en magenta avec un contour noir, et
cette couleur n’indique pas la corrélation.</p>
<div class="warn">Si l’itération ne converge pas pour une image, l’analyse s’arrête avec une erreur et les résultats jusqu’à cette image ne sont
pas conservés. Commencez par une courte plage d’images.</div>

<h3>8.1 Valeurs initiales à partir de la taille d’une déformation locale</h3>
<p>Pour une déformation locale approximativement circulaire, le rayon de la déformation fournit des valeurs initiales telles que le nombre de
points de contrôle.</p>
<ol>
  <li>Dans <b>Rayon de déformation locale</b>, saisissez en px le rayon approximatif de la région déformée.</li>
  <li>Dans <b>Divisions du rayon</b>, saisissez une valeur de 2 à 6. Un plus grand nombre de divisions produit des segments plus fins, qui peuvent représenter une déformation plus fine mais sont aussi plus sensibles au bruit de l’image.</li>
  <li>Cliquez sur <b>Suggérer des paramètres</b>.</li>
</ol>
<p>SHINARI-2D obtient la taille cible du segment <code>h</code> en divisant le rayon par le nombre de divisions du rayon, avec un minimum de 2\u00a0px. Il
calcule ensuite les valeurs des champs ci-dessous et remplace les valeurs déjà saisies.</p>
<table>
  <tr><th>Libellé de l’interface</th><th>Valeur saisie</th></tr>
  <tr><td><b>Points de contrôle X</b>, <b>Points de contrôle Y</b></td><td>La largeur et la hauteur de la ROI, chacune divisée par
      <code>h</code>, donnent les nombres de segments. Pour chaque axe, ce nombre est arrondi à l’entier le plus proche et ramené dans la plage de 2 à 60. Deux points sont ajoutés pour le degré. Lorsque la case <b>Activer la ROI</b> n’est pas cochée, ces champs ne sont pas modifiés.</td></tr>
  <tr><td><b>Degré de la B-spline</b></td><td>2.</td></tr>
  <tr><td><b>Points d’évaluation par axe</b></td><td>Le plus grand des nombres de segments selon X et selon Y, plus 1, avec un minimum
      de 21.</td></tr>
</table>
<div class="tip">Les valeurs calculées sont des points de départ géométriques. Le motif et le bruit de l’image ne sont pas pris en compte dans le
calcul.</div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-9"></a>
<h2>9. Optimisation</h2>
<p>L’optimisation compare des tailles d’imagette candidates sur vos propres images et recommande une valeur pour l’analyse. En mode standard, cette comparaison est appelée comparaison des tailles d’imagette. Suivez ces étapes.</p>
<ol>
  <li>Dans l’onglet <b>Entrée</b>, ouvrez les données d’entrée et définissez la plage d’images et la ROI. La comparaison utilise cette plage.</li>
  <li>Dans l’onglet <b>Optimisation</b>, saisissez dans le champ <b>Imagette</b> les tailles d’imagette minimale et maximale à comparer.</li>
  <li>Cliquez sur <b>Lancer l’optimisation</b>. Si vous l’arrêtez avec <b>Arrêter l’optimisation</b>, aucune recommandation n’est formulée.</li>
  <li>À la fin de la comparaison, l’écran des résultats s’ouvre dans une fenêtre distincte.</li>
  <li>Examinez la recommandation et saisissez vous-même la valeur dans le champ <b>Imagette</b> de l’onglet <b>Analyse</b>.</li>
</ol>
<p>SHINARI-2D compare les candidats dans l’ordre suivant.</p>
<ol>
  <li>Il vérifie toutes les images de la plage et sélectionne jusqu’à 64\u00a0images pour la comparaison, y compris des scènes présentant de grands changements.</li>
  <li>Il estime l’amplitude du mouvement dans les images et définit une zone de recherche unique, comprise entre 6 et 128\u00a0px, commune à tous les candidats. La zone de recherche du §9.2 correspond à cette valeur, qui est distincte du champ <b>Zone de recherche</b> de l’onglet <b>Analyse</b>.</li>
  <li>Il analyse les images sélectionnées avec chaque imagette candidate. Si la zone de recherche est jugée trop petite, il l’élargit et répète une fois la comparaison.</li>
  <li>Il sélectionne un candidat selon les règles du §9.2 et le vérifie sur toutes les images de la plage.</li>
</ol>
<p>Tous les candidats sont comparés dans les mêmes conditions, sans utiliser les valeurs de l’onglet <b>Analyse</b>.</p>
<ul>
  <li>La méthode d’analyse est ZNCC et la méthode sous-pixel est <b>Ajustement gaussien</b>. Chaque image est appariée sans utiliser la solution de l’image précédente.</li>
  <li>L’image de référence est la première image de la plage. Une image de référence créée avec <b>Référence personnalisée</b> n’est pas utilisée.</li>
  <li>L’espacement des points de mesure est défini à partir de la taille de la ROI pour obtenir environ 700 points par image.</li>
  <li>La correction et le prétraitement des images ne sont pas utilisés.</li>
</ul>
<p>Les paramètres ne peuvent pas être modifiés pendant l’optimisation.</p>

<h3>9.1 Plage des tailles d’imagette</h3>
<p>Le champ <b>Imagette</b> de l’onglet <b>Optimisation</b> reçoit les tailles minimale et maximale à comparer, en px. Les valeurs par défaut sont 9 et 49\u00a0; toutes les tailles impaires comprises entre ces limites sont candidates. Le §6.2 décrit le compromis lié à la taille d’imagette.</p>

<h3>9.2 Choix de la recommandation</h3>
<p>Le <b>taux de réussite de l’analyse CIN</b> est le pourcentage de tous les points de mesure prévus dans les images comparées qui sont analysés avec succès\u00a0; une valeur élevée est préférable. Un point n’est considéré comme réussi que si les trois conditions suivantes sont réunies.</p>
<ul>
  <li>Le déplacement <code>u, v</code> et la valeur de corrélation sont finis.</li>
  <li>La valeur de corrélation est supérieure ou égale à 0,60.</li>
  <li><code>|u|, |v| &lt; zone de recherche − 1 px</code>, c’est-à-dire que la position appariée n’a pas atteint le bord de la zone de recherche.</li>
</ul>
<p>Un point qui ne satisfait pas à l’une de ces conditions est un <b>point en échec</b>, même s’il possède une valeur, et reste dans le dénominateur. Le taux de réussite indique combien de points satisfont aux conditions de suivi\u00a0; il ne garantit pas la précision du déplacement ou de la déformation.</p>
<p>La recommandation est choisie dans l’ordre suivant.</p>
<ol>
  <li>Parmi les candidats dont la zone de recherche s’est révélée suffisante et dont le taux de réussite est de 100\u00a0%, la plus petite imagette devient la <b>recommandation</b>.</li>
  <li>En l’absence d’un tel candidat, la plus petite imagette qui satisfait aux quatre conditions suivantes devient la <b>recommandation provisoire</b>. Avec une recommandation provisoire, l’analyse échoue à certains points de mesure.
    <ul>
      <li>Sa zone de recherche s’est révélée suffisante.</li>
      <li>Son taux de réussite est d’au moins 99\u00a0%.</li>
      <li>Il existe au moins deux candidats plus grands dont la zone de recherche s’est également révélée suffisante.</li>
      <li>Son taux de réussite est inférieur d’au plus 0,5 point de pourcentage au taux le plus élevé parmi ces candidats plus grands.</li>
    </ul>
  </li>
</ol>
<p>Si aucun candidat ne satisfait à l’une de ces règles, aucune imagette n’est recommandée\u00a0; élargissez la plage des tailles d’imagette et relancez la comparaison.</p>
<p>Une fois un candidat choisi, SHINARI-2D le vérifie sur toutes les images de la plage. Cette étape est appelée <b>vérification sur toutes les images</b>. Une recommandation exige au moins trois images. Même lorsque le suivi réussit, il arrive qu’aucune recommandation ne soit formulée si le type de déformation ne peut pas être déterminé, comme pour une déformation biaxiale ou un cisaillement pur. La vérification sur toutes les images analyse les images une première fois avec la première image comme référence, puis une seconde fois avec l’image précédente comme référence. Si le mouvement peut être déterminé pour moins de 95\u00a0% des paires d’images dont l’image de référence est l’image précédente, la vérification échoue et aucune recommandation n’est formulée.</p>
<p>Le §21 explique comment lire l’écran des résultats.</p>

<h3>9.3 Indicateurs utilisés avec les images de vérité terrain <b>[mode laboratoire uniquement]</b></h3>
<p>La comparaison des traitements sous-pixel et spatiaux du §9.5 compare les paramètres sur des images générées dont les valeurs réelles sont connues. Ces images sont appelées <b>images de vérité terrain</b>. Les points de mesure où l’erreur par rapport à la vérité terrain est calculée sont appelés <b>points évalués</b>. L’écran des résultats affiche les indicateurs suivants.</p>
<table>
  <tr><th>Nom affiché</th><th>Signification et sens préférable</th></tr>
  <tr><td><b>RMSE du déplacement [px]</b></td><td>Racine de l’erreur quadratique moyenne (RMSE) du déplacement\u00a0: racine carrée de la moyenne des carrés de la norme de la différence entre le déplacement mesuré et la vérité terrain aux points valides. Une valeur faible est préférable. Les points valides sont les points évalués dont les coordonnées, les deux composantes du déplacement mesuré et les trois composantes de déformation du résultat et de la vérité terrain sont toutes finies. Les points en échec sont exclus de cette moyenne\u00a0; interprétez-la donc avec le taux d’échec de l’analyse CIN. Si tous les points échouent, la valeur est une valeur de remplacement et non une erreur mesurée.</td></tr>
  <tr><td><b>Restitution d’amplitude du déplacement à courte longueur d’onde [%]</b></td><td>Après soustraction de la translation moyenne aux points valides, cet indicateur mesure la part de la composante du déplacement ayant la même forme que la vérité terrain qui subsiste dans le résultat mesuré. Une valeur proche de 100\u00a0% est préférable\u00a0: moins de 100\u00a0% indique une atténuation et plus de 100\u00a0% une surestimation. La valeur peut être de 100\u00a0% même en présence d’une erreur de forme différente\u00a0; vérifiez donc aussi la RMSE du déplacement et le taux d’échec de l’analyse CIN. Les valeurs sont limitées à 0–200\u00a0%.</td></tr>
  <tr><td><b>Taux d’échec de l’analyse CIN [%]</b></td><td>Pourcentage de tous les points prévus pour l’évaluation dont le déplacement ou la déformation requis n’est pas fini. Une valeur faible est préférable. Si une condition ne peut pas du tout être exécutée, tous les points sont considérés comme en échec et le taux est de 100\u00a0%.</td></tr>
  <tr><td><b>Erreur de déformation normalisée (vérité terrain) [0–1]</b></td><td>Norme de l’erreur sur les trois composantes de déformation, divisée par le 95e percentile de la norme de la déformation de vérité terrain sur les points évalués de chaque image générée, puis limitée à 0–1. La moyenne porte sur tous les points prévus pour l’évaluation et un point en échec contribue pour 1. Une valeur faible est préférable.</td></tr>
</table>

<h3>9.4 Compromis des traitements spatiaux</h3>
<p>Le groupe <b>Paramètres CIN</b> de l’onglet <b>Analyse</b> comporte trois paramètres qui réduisent le bruit du déplacement et de la déformation. L’augmentation de chacun réduit le bruit mais atténue aussi les déformations fines.</p>
<table>
  <tr><th>Paramètre</th><th>Effet de son augmentation</th></tr>
  <tr><td><b>Lissage du déplacement σ</b> <b>[mode laboratoire uniquement]</b></td><td>Réduit la dispersion locale et les artefacts en bandes dans le champ de déplacement. Atténue aussi les déplacements à courte longueur d’onde et les maxima locaux de déformation. §6.8</td></tr>
  <tr><td><b>Fenêtre de déformation N×N</b></td><td>Estime les gradients de déplacement sur une zone plus large, ce qui réduit le bruit de déformation. Les déformations limitées à de petites zones sont moyennées et les frontières deviennent floues. §6.9</td></tr>
  <tr><td><b>Régulariser le déplacement</b>, <b>Longueur d’onde à 90\u00a0% [px]</b></td><td>Atténue les variations spatiales brusques dans le champ de déplacement, ce qui réduit le bruit isolé et les artefacts en bandes. Les gradients de déplacement réellement abrupts sont également atténués. Près des bords de la grille, même la valeur d’une déformation uniforme peut changer.</td></tr>
</table>
<p><b>Régulariser le déplacement</b> est désactivé par défaut. Sur une grille régulière, activez cette option et saisissez une longueur d’onde en pixels de l’image dans <b>Longueur d’onde à 90\u00a0% [px]</b>. Par exemple, avec un réglage de 50\u00a0px, un déplacement sinusoïdal de période 50\u00a0px suivant un axe de la grille conserve 90\u00a0% de son amplitude après régularisation à l’intérieur de la grille. Les ondes plus longues conservent davantage d’amplitude, et les ondes plus courtes en perdent davantage. Pour préserver des déformations plus fines, choisissez une longueur d’onde plus courte.</p>
<p>La plus courte longueur d’onde représentable suivant un axe de la grille vaut deux fois l’espacement des points. Un cran en dessous de cette longueur d’onde, <b>Toutes ≥ 90\u00a0%</b> fixe le coefficient de régularisation à zéro. Un faible coefficient enregistré porte la même indication si toutes les ondes représentables conservent au moins 90\u00a0% de leur amplitude. Avec muDIC, les points de mesure peuvent être irrégulièrement espacés dans l’image. Le coefficient <b>Régularisation λ</b> règle alors l’intensité de la régularisation.</p>
<p>En mode laboratoire, la comparaison du §9.5 montre l’effet de ces paramètres.</p>

<h3>9.5 Comparaison des traitements sous-pixel et spatiaux <b>[mode laboratoire uniquement]</b></h3>
<p>La comparaison des traitements sous-pixel et spatiaux génère des images de vérité terrain à partir de l’entrée et compare le choix de la méthode sous-pixel ainsi que l’effet du lissage du déplacement, de la fenêtre de déformation et de la régularisation du déplacement. Le §9.3 décrit les indicateurs. Les résultats ne sont pas appliqués automatiquement aux paramètres.</p>

<h4>Lancement de la comparaison</h4>
<ol>
  <li>Lancez la comparaison des tailles d’imagette. Elle doit produire une recommandation ou une recommandation provisoire. La comparaison des traitements sous-pixel et spatiaux ne peut pas être lancée à partir d’une comparaison des tailles d’imagette enregistrée. Même si vous saisissez une valeur dans <b>Imagette</b> de l’onglet <b>Analyse</b>, la comparaison suivante utilise le candidat choisi dans l’écran des résultats. Jusqu’à son lancement, conservez l’entrée, la plage d’images, la ROI et les autres paramètres de comparaison.</li>
  <li>Cliquez sur <b>Lancer la comparaison</b> dans le groupe <b>Comparaison des traitements sous-pixel et spatiaux</b> de l’onglet <b>Optimisation</b>. La comparaison utilise l’imagette recommandée. Pour comparer un autre candidat, sélectionnez-le dans l’écran des résultats de la comparaison des tailles d’imagette et cliquez sur le bouton correspondant, par exemple <b>Comparer les traitements sous-pixel et spatiaux avec 21×21</b>.</li>
  <li>Si <b>Échelle mm/px</b> n’est pas définie, elle vous est demandée au lancement. Cliquer sur <b>OK</b> sans saisir de valeur ne lance pas la comparaison. La valeur saisie est reportée dans <b>Échelle mm/px</b> de l’onglet <b>Entrée</b>. L’échelle sert uniquement à afficher les longueurs en unités réelles dans l’écran des résultats et n’a aucun effet sur le calcul.</li>
  <li>Lancez la comparaison depuis la boîte de confirmation. Pour l’arrêter, cliquez sur <b>Arrêter la comparaison</b>.</li>
</ol>

<h4>Déformations générées</h4>
<p>La comparaison utilise une région découpée au centre de la ROI dans la première image de la plage. Ci-dessous, <code>L</code> désigne la taille d’imagette utilisée pour la comparaison, augmentée de 8\u00a0px. La largeur et la hauteur de la ROI doivent être d’au moins <code>7L</code>. Chaque côté de la région découpée correspond à la plus grande des valeurs 256\u00a0px et <code>7L</code>, ou à la taille de la ROI si celle-ci est plus petite.</p>
<p>Les huit déformations suivantes sont appliquées à la région découpée.</p>
<table>
  <tr><th>Nom dans l’écran des résultats</th><th>Déformation</th></tr>
  <tr><td><b>Translation uniforme (sous-pixel)</b></td><td>Tous les points se déplacent de <code>u = 0.17 px</code>, <code>v = −0.13 px</code>.</td></tr>
  <tr><td><b>Translation uniforme (observée)</b></td><td>Tous les points se déplacent d’une quantité définie à partir du mouvement mesuré lors de la vérification sur toutes les images.</td></tr>
  <tr><td><b>Courte longueur d’onde</b>, <b>Longueur d’onde moyenne</b>, <b>Grande longueur d’onde</b></td><td>Déformation ondulée de longueur d’onde <code>λ</code> égale respectivement à <code>2L</code>, <code>4L</code> et <code>6L</code>.</td></tr>
  <tr><td><b>Locale (étroite)</b>, <b>Locale (moyenne)</b>, <b>Locale (large)</b></td><td>Déformation locale de rayon <code>r</code> égal respectivement à <code>L</code>, <code>2L</code> et <code>3L</code>.</td></tr>
</table>
<p>La vérité terrain des déformations ondulées est <code>u = 0.23 + 0.15 sin(2πx/λ) cos(2πy/λ) px</code> et <code>v = −0.19 + 0.12 cos(2πx/λ) sin(2πy/λ) px</code>.</p>
<p>Une déformation locale est une déformation gaussienne centrée au milieu de la région découpée, avec <code>εxx = 0.005</code> au centre. Si <code>X</code> et <code>Y</code> sont les écarts signés par rapport au centre, la vérité terrain est <code>u = 0.005 X G px</code> et <code>v = −0.005 r G px</code>, où <code>G = exp(−(X²+Y²)/(2r²))</code>. Pour les déformations locales, seuls les points dont la déformation de vérité terrain atteint au moins 5\u00a0% de la valeur au centre sont évalués.</p>
<p>Le §21 décrit l’écran des résultats.</p>

<h4>Déroulement de la comparaison et agrégation</h4>
<p>La comparaison se déroule dans l’ordre suivant.</p>
<ol>
  <li>Quatre méthodes sous-pixel sont comparées\u00a0: <b>Ajustement parabolique</b>, <b>Ajustement gaussien</b>, <b>IC-GN</b> avec <b>bspline3</b> et <b>IC-GN</b> avec <b>bspline5</b>. Dans cette comparaison, les deux méthodes IC-GN utilisent la fonction de forme du premier ordre, quel que soit l’ordre choisi dans les paramètres d’analyse. Les quatre conditions sont <b>Translation uniforme (sous-pixel)</b> sans bruit, <b>Courte longueur d’onde</b> sans bruit, <b>Courte longueur d’onde</b> avec un essai bruité et <b>Locale (étroite)</b> avec un essai bruité.</li>
  <li>Une méthode est sélectionnée comme <b>Recommandation</b>.</li>
  <li>La méthode sélectionnée analyse les conditions restantes et les valeurs des traitements spatiaux sont comparées. <b>Lissage du déplacement σ</b> prend les valeurs 0\u00a0; 0,5\u00a0; 1,0\u00a0; 1,5\u00a0; 2,0 et 2,5. <b>Fenêtre de déformation N×N</b> prend les valeurs 1, 3, 5 et 7. La <b>régularisation du déplacement</b> compare l’absence de régularisation avec quatre intensités. Les longueurs d’onde correspondantes à 90\u00a0% d’amplitude sont affichées en pixels de l’image. Lorsqu’un paramètre varie, les deux autres restent à leur valeur neutre (sans traitement).</li>
</ol>
<p>Chaque graphique de l’écran des résultats agrège des conditions différentes.</p>
<table>
  <tr><th>Valeur dans l’écran des résultats</th><th>Données agrégées</th></tr>
  <tr><td><b>RMSE du déplacement [px]</b> et <b>Taux d’échec de l’analyse CIN [%]</b> dans l’onglet <b>Méthode sous-pixel</b></td><td>Les points évalués des quatre conditions ci-dessus, regroupés.</td></tr>
  <tr><td><b>Restitution d’amplitude du déplacement à courte longueur d’onde [%]</b> dans l’onglet <b>Méthode sous-pixel</b></td>
      <td>Les deux conditions à courte longueur d’onde parmi les quatre.</td></tr>
  <tr><td><b>Erreur par rapport à la vérité terrain</b> dans l’onglet <b>Traitement spatial</b></td><td>La <b>valeur globale</b> de l’erreur de déformation normalisée (vérité terrain)\u00a0: moyenne à poids égal des trois déformations ondulées et des trois déformations locales. Les deux mouvements uniformes sont exclus, car leur déformation de vérité terrain est nulle et leur erreur est donc toujours égale au maximum de 1. Les valeurs avec et sans bruit sont affichées séparément.</td></tr>
  <tr><td><b>Réponse aux courtes longueurs d’onde</b> dans l’onglet <b>Traitement spatial</b></td><td>La déformation à courte longueur d’onde uniquement. Dans les onglets <b>Lissage du déplacement σ</b> et <b>Longueur d’onde à 90\u00a0% [px]</b>, c’est la restitution de l’amplitude du déplacement\u00a0: moyenne à poids égal de la valeur sans bruit et de la valeur combinée des trois essais bruités. Dans l’onglet <b>Fenêtre de déformation N×N</b>, c’est l’erreur de déformation normalisée par rapport à la vérité terrain, affichée séparément sans bruit et avec bruit. Comme l’agrégation diffère, cette valeur ne correspond pas toujours à celle de l’onglet <b>Méthode sous-pixel</b> pour le même paramètre.</td></tr>
</table>

<h4>Condition de bruit synthétique</h4>
<p>Les conditions bruitées ajoutent à l’image de référence et à l’image déformée un bruit gaussien égal à 4\u00a0% de l’écart type de l’intensité de l’image dans la région découpée, avec des graines aléatoires distinctes. Pour les images à valeurs entières, l’écart type du bruit est d’au moins une unité d’intensité. La comparaison qui sélectionne la méthode sous-pixel utilise un essai par condition bruitée. La comparaison des traitements spatiaux avec la méthode retenue utilise trois tirages au même niveau de bruit par type de déformation.</p>
<p>Les résultats classent les paramètres pour la région découpée et les déformations ci-dessus. La restitution de l’amplitude du déplacement à courte longueur d’onde est une valeur obtenue à une seule longueur d’onde, et non une mesure de la résolution spatiale effective.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-10"></a>
<h2>10. Exécution</h2>
<p>Lancez l’analyse avec <b>Lancer l’analyse</b> dans l’onglet <b>Exécution</b>. Si <b>Prétraiter les images</b> est activé, le prétraitement des images se termine avant le début de l’analyse. Si des résultats non enregistrés existent, une boîte de confirmation apparaît et <b>Oui</b> abandonne ces résultats et poursuit l’opération.</p>
<p>Pendant l’analyse et le prétraitement des images qui la précède, les paramètres d’analyse et les étapes de l’onglet <b>Prétraitement</b> ne peuvent pas être modifiés. D’autres paramètres, comme <b>Fréquence d’images [fps]</b> et <b>Filtre temporel</b>, peuvent être modifiés. Le §23 décrit l’utilisation de la fenêtre de prétraitement pendant cette période.</p>
<p>Pour arrêter l’analyse avant la fin, cliquez sur <b>Arrêter l’analyse</b> ou sur <b>Annuler</b> dans l’affichage de progression. Les résultats conservés dépendent de la manière dont l’analyse se termine.</p>
<table>
  <tr><th>Fin</th><th>Résultats conservés</th></tr>
  <tr><td>Terminée</td><td>Toutes les images</td></tr>
  <tr><td>Terminée avec un avertissement</td><td>Toutes les images lues. Une boîte de dialogue <b>Avertissement</b> contenant les détails apparaît, par exemple lorsque la dernière image vidéo ne peut pas être lue. §2.2</td></tr>
  <tr><td>Arrêtée</td><td>Sur CPU, les images analysées avant l’arrêt. Sur GPU, aucune</td></tr>
  <tr><td>Erreur</td><td>Aucun</td></tr>
</table>
<p>Le §25 explique comment savoir pourquoi le CPU a été utilisé avec <b>Unité de calcul</b> réglée sur <b>Auto</b>.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-11"></a>
<h2>11. Exportation</h2>
<p>Les résultats d’analyse existent sous trois états. Les résultats <b>bruts</b> ne comportent ni correction ni filtre temporel, les résultats <b>après correction</b> comprennent le <b>Post-traitement / correction</b> et les résultats <b>après filtrage</b> ont subi un filtre temporel. L’état affiché dans le volet droit est sélectionné avec <b>Affichage</b>. L’état enregistré dépend du type de sortie.</p>
<table>
  <tr><th>Sortie</th><th>État enregistré</th></tr>
  <tr><td>CSV par imagette</td><td>Sélectionné dans <b>Données exportées</b> à chaque exportation. §11.4</td></tr>
  <tr><td>Image, vidéo</td><td>État affiché dans le volet droit.</td></tr>
  <tr><td>Projet</td><td>Résultats bruts. Pour une analyse individuelle, les résultats calculés du filtre temporel qui correspondent aux paramètres actuels sont enregistrés comme série distincte. Un projet enregistré par une analyse par lots ne contient pas les résultats du filtre temporel.</td></tr>
</table>
<p>En mode laboratoire, les estimations temporelles pondérées par la corrélation peuvent également être exportées, comme décrit au §17.</p>

<h3>11.1 Dossiers d’enregistrement par défaut</h3>
<p>Les destinations par défaut sont des dossiers propres à chaque type de fichier dans <code>User_Analysis_Output</code>, à l’intérieur du dossier où vous avez extrait le ZIP.</p>
<table>
  <tr><th>Dossier</th><th>Contenu</th></tr>
  <tr><td><code>Snapshots</code></td><td>Images et graphiques de série temporelle</td></tr>
  <tr><td><code>Projects</code></td><td>Projets</td></tr>
  <tr><td><code>Presets</code></td><td>Préréglages d’analyse, de prétraitement et de style de sortie. Un préréglage de style de sortie est nommé <code>&lt;nom&gt;.plot_style.json</code>.</td></tr>
  <tr><td><code>CSV</code></td><td>Fichiers CSV par imagette</td></tr>
  <tr><td><code>Videos</code></td><td>Vidéos</td></tr>
  <tr><td><code>Processed_Images</code></td><td>Exportations de la fenêtre de prétraitement. §23</td></tr>
  <tr><td><code>Reports</code></td><td>Rapports d’optimisation et journaux de <b>Traitement par lots</b> dans la fenêtre de prétraitement</td></tr>
</table>
<ul>
  <li>Après avoir extrait une nouvelle version dans un autre dossier, déplacez le contenu de l’ancien <code>User_Analysis_Output</code> vers <code>User_Analysis_Output</code> dans le nouveau dossier. Ce contenu n’est pas transféré automatiquement.</li>
  <li>Si le dossier extrait n’est pas accessible en écriture, <code>SHINARI-2D\\User_Analysis_Output</code> dans votre dossier Documents est utilisé jusqu’à la fermeture de SHINARI-2D. Les styles de graphique enregistrés à cet emplacement restent disponibles dans la liste des styles au prochain démarrage.</li>
</ul>

<h3>11.2 Exporter une vidéo</h3>
<p><b>Exporter la vidéo</b> enregistre le volet droit dans une vidéo AVI avec le codec <code>XVID</code>. Tout ce qui est dessiné dans la vue apparaît dans la vidéo. La barre de couleurs elle-même n’est pas incluse.</p>

<h4>Utilisation</h4>
<ol>
  <li>Lancez une analyse ou chargez un fichier <code>.dicproj</code>.</li>
  <li>Configurez le volet droit tel qu’il doit apparaître dans la vidéo.</li>
  <li>Réglez la valeur de <b>Vitesse</b> dans les commandes de lecture du volet droit.</li>
  <li>Cliquez sur <b>Exporter la vidéo</b> sous <b>Exportation / enregistrement</b> dans l’onglet <b>Exécution</b>.</li>
  <li>Choisissez le nom et la destination du fichier.</li>
  <li>Vérifiez le nombre d’images de sortie et la durée dans la boîte de confirmation, puis poursuivez.</li>
</ol>
<p>La fenêtre répond lentement pendant l’écriture d’une vidéo de plusieurs milliers d’images.</p>

<h4>Vitesse et durée de la vidéo</h4>
<p><b>Vitesse</b> dans les commandes de lecture s’applique à la lecture à l’écran et à l’exportation vidéo. Choisissez le multiplicateur avec le curseur ou saisissez une valeur positive quelconque dans le champ. Les boutons ◀◀ et ▶▶ reculent ou avancent d’une seconde de lecture à la vitesse sélectionnée, et ◀ et ▶ reculent ou avancent d’une image.</p>
<p>La durée découle des formules ci-dessous. L’intervalle entre images de l’analyse est la valeur du champ <b>Intervalle entre images</b> utilisée lors de l’analyse.</p>
<ul>
  <li><code>fréquence d’échantillonnage [Hz] = fréquence d’images [fps] ÷ intervalle entre images de l’analyse</code></li>
  <li><code>durée de la vidéo [s] ≈ nombre d’images lues ÷ (fréquence d’échantillonnage × multiplicateur de vitesse)</code></li>
</ul>
<p>Par exemple, 3\u00a0000\u00a0images acquises à 1\u00a0000\u00a0images par seconde et chargées avec un intervalle entre images de l’analyse de 1 ont une fréquence d’échantillonnage de 1\u00a0000\u00a0Hz et durent 3\u00a0secondes à 1×.</p>
<p>Le multiplicateur pour une durée cible est le temps d’acquisition divisé par cette durée. Par exemple, des images couvrant 4\u00a0secondes d’acquisition produisent une vidéo d’environ 10\u00a0secondes à 0,4× et d’environ 1\u00a0seconde à 4,0×.</p>
<p>Lorsque la fréquence d’images n’est pas définie, la séquence entière est lue en 10\u00a0secondes à 1×.</p>
<p>Si les paramètres donnent plus de 60\u00a0images par seconde, des images sont sautées pour maintenir la fréquence à 60 ou moins. La vidéo conserve approximativement la durée prévue.</p>

<h3>11.3 Exporter une image</h3>
<p><b>Exporter l’image</b> enregistre le volet droit actuel au format PNG sans ouvrir de boîte de dialogue. Lorsqu’une cartographie est affichée, la barre de couleurs actuelle est ajoutée à droite de l’image.</p>
<ul>
  <li><b>Choisir</b> sous <b>Dossier de sortie des images</b> modifie la destination. Les graphiques de série temporelle utilisent le même dossier.</li>
  <li>Le nom du fichier est généré à partir du nom de l’entrée, du numéro d’image d’entrée, du mode d’affichage, du champ et de l’heure de l’enregistrement.</li>
</ul>

<h3>11.4 CSV par imagette</h3>
<p><b>CSV par imagette</b> enregistre les valeurs de chaque imagette et de chaque image dans un fichier CSV pour une analyse numérique dans des programmes externes tels qu’Excel, Python ou MATLAB. Pour rouvrir les résultats dans SHINARI-2D, enregistrez plutôt un projet.</p>

<h4>Utilisation</h4>
<ol>
  <li>Cliquez sur <b>CSV par imagette</b> dans l’onglet <b>Exécution</b>.</li>
  <li>Choisissez l’état dans <b>Données exportées</b>.</li>
  <li>Sélectionnez les composantes. Les dix composantes sont U, V, Exx, Eyy, Exy, ε1, ε2, γ1, θ_p et le coefficient de corrélation.</li>
  <li>Vérifiez le nombre de colonnes et la taille estimée, puis cliquez sur <b>Enregistrer</b>.</li>
  <li>Choisissez la destination.</li>
</ol>
<p>Lorsque le <b>Mode d’incompressibilité</b> est activé en mode laboratoire, le groupe <b>Déformations dérivées</b> propose également les composantes ajoutées à <b>Champ</b>\u00a0: <b>ε_zz (linéaire)</b> et <b>γ_eq</b> avec <b>Approximation linéaire</b>, ou <b>ε_zz (finie)</b> avec <b>Déformations finies</b>. Si <b>Champ</b> affiche l’une de ces composantes, celle-ci est sélectionnée dès le départ.</p>

<h4>Données exportées</h4>
<table>
  <tr><th><b>Données exportées</b></th><th>Valeurs enregistrées</th><th>Disponibilité</th></tr>
  <tr><td><b>Brutes</b></td><td>Sans correction ni filtre temporel</td><td>Toujours</td></tr>
  <tr><td><b>Après correction</b></td><td><b>Post-traitement / correction</b> inclus</td><td><b>Appliquer la correction</b> est activé</td></tr>
  <tr><td><b>Après filtrage</b></td><td>Filtre temporel appliqué aux valeurs corrigées lorsque <b>Appliquer la correction</b> est activé, et aux valeurs brutes lorsqu’il est désactivé.</td><td>Au moins un filtre temporel est activé. Il n’est pas nécessaire de cliquer sur <b>Appliquer à tous les résultats d’analyse</b>.</td></tr>
  <tr><td><b>Estimation temporelle pondérée par la corrélation (calculée)</b> <b>[mode laboratoire uniquement]</b></td><td>Estimation temporelle pondérée par la corrélation</td><td>Un résultat calculé correspond aux paramètres actuels</td></tr>
</table>

<h4>Format du fichier</h4>
<p>L’encodage est cp932 et les lignes se terminent par CRLF. La première ligne, <code>SHINARI-2D-SUBSET-CSV</code>, identifie le fichier. La deuxième ligne, <code>Version,1.4.0.0</code>, indique la version de la structure du CSV. Les éléments ci-dessous commencent à la troisième ligne et une ligne vide les sépare des en-têtes de colonnes et des lignes de données.</p>
<table>
  <tr><th>Élément</th><th>Valeur</th></tr>
  <tr><td>Type</td><td>Avec déformation, le terme japonais correspondant à la mesure de déformation. Sans déformation, le terme japonais correspondant à «\u00a0déplacement\u00a0» lorsque seul le déplacement est sélectionné, à «\u00a0coefficient de corrélation\u00a0» lorsque seule la corrélation est sélectionnée, ou à «\u00a0composantes sélectionnées\u00a0» lorsque les deux sont sélectionnés.</td></tr>
  <tr><td>Unit</td><td><code>strain</code> pour les seules composantes de déformation, <code>pixel</code> pour le seul déplacement et <code>mixed</code> dans les autres cas.</td></tr>
  <tr><td>Movie Total Frame</td><td>Nombre total d’images d’entrée. Si les résultats sont exportés sans les images sources, la valeur est celle du Movie Frame de la dernière ligne.</td></tr>
  <tr><td>Movie Base Frame</td><td>Image de début de l’analyse, numérotée à partir de 1.</td></tr>
  <tr><td>Subset Count</td><td>Nombre d’imagettes.</td></tr>
  <tr><td>Components</td><td>Composantes sélectionnées séparées par des points-virgules, par exemple <code>u;v;exx</code>.</td></tr>
  <tr><td>Export State</td><td><code>raw</code>, <code>corrected</code>, <code>filtered</code> ou <code>temporal_estimate</code>.</td></tr>
  <tr><td>Component Units</td><td>Unité de chaque composante, par exemple <code>u=pixel;exx=strain;theta_p=rad;correlation=1</code>.</td></tr>
  <tr><td>Strain Measure</td><td>Mesure de déformation, enregistrée uniquement lorsque la déformation est sélectionnée.</td></tr>
</table>
<p>Un CSV enregistré par une analyse par lots utilise la même structure. Son Export State est <code>raw</code>, <code>corrected</code> ou <code>filtered</code>, selon la correction et les filtres temporels des paramètres utilisés.</p>
<p>Le nombre de lignes d’éléments et de colonnes dépend des composantes sélectionnées. Dans les programmes externes, lisez la ligne suivant la ligne vide comme en-têtes de colonnes et recherchez les colonnes par leur nom.</p>

<h4>Colonnes et lignes</h4>
<p>Les trois premières colonnes sont Serial No, Strain Frame et Movie Frame. Serial No et Strain Frame sont des numéros consécutifs qui commencent à 1 sur la ligne de référence. Movie Frame est le numéro de l’image d’entrée, commençant à 1.</p>
<p>Les composantes sélectionnées commencent à la quatrième colonne, dans l’ordre <code>u;v;exx;eyy;exy;e1;e2;gamma_max;theta_p;correlation</code>. Les colonnes <code>ezz</code>, <code>ezz_finite</code> et <code>gamma_eq</code> précèdent <code>correlation</code>. Chaque en-tête de colonne indique la composante, puis la ligne et la colonne de l’imagette entre crochets, avec des libellés de ligne et de colonne en japonais. Par exemple, un en-tête pour U commence par <code>u(pixel)</code>.</p>
<p>Les en-têtes utilisent des indices de ligne et de colonne de grille commençant à zéro, identiques à ceux affichés à l’écran pour les points épinglés. Ce ne sont pas des coordonnées de pixels de l’image. L’imagette en haut à gauche se trouve à la ligne 0, colonne 0. Les numéros de colonne augmentent vers la droite et les numéros de ligne vers le bas. Une grille de 2 lignes et 3 colonnes est enregistrée dans l’ordre <code>(0,0) → (0,1) → (0,2) → (1,0) → (1,1) → (1,2)</code>.</p>
<p>Les noms des composantes de déformation sont en japonais. εx, εy et εxy correspondent à Exx, Eyy et Exy. φ est le même angle que θ_p affiché\u00a0; il est indiqué en degrés à l’écran et en radians dans le CSV. Les déformations principales sont calculées pour chaque point de grille à partir du cercle de Mohr\u00a0:</p>
<ul>
  <li><code>ε1, ε2 = (εx + εy)/2 ± √((εx − εy)²/4 + εxy²)</code></li>
  <li><code>γ1 = ε1 − ε2</code></li>
  <li><code>φ = 0.5 · atan2(2εxy, εx − εy)</code> [rad]</li>
</ul>
<p>La première ligne de données est la ligne de référence\u00a0; elle contient <code>0.00000000</code> pour le déplacement et la déformation et <code>nan</code> pour la corrélation. Son Movie Frame est égal à Movie Base Frame avec une référence fixe et vaut <code>0</code> avec <b>Référence personnalisée</b>. Les valeurs manquantes sont <code>nan</code>.</p>
<p>La colonne de corrélation contient la valeur de corrélation mesurée pour chaque point et chaque image. Le §15.3 décrit les valeurs de corrélation après correction.</p>
<p>Le dossier de destination conserve <code>.shinari-export.lock</code>, un marqueur de 1 octet qui empêche le chevauchement de deux exportations vers un même dossier. Le même fichier apparaît là où les vidéos et les préréglages sont enregistrés\u00a0; vous pouvez le supprimer une fois l’exportation terminée.</p>

<div class="warn"><b>Taille du fichier</b>\u00a0: avec de nombreuses imagettes et images, le CSV atteint plusieurs Go. Son écriture peut prendre plusieurs minutes.</div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-12"></a>
<h2>12. Choix du mode d’enregistrement</h2>
<p>Trois méthodes permettent d’enregistrer les paramètres et les résultats d’analyse. Elles se trouvent toutes sous <b>Exportation / enregistrement</b> dans l’onglet <b>Exécution</b>.</p>

<table>
  <tr>
    <th>Objectif</th><th>Fonction</th><th>Extension</th><th>Contenu</th>
  </tr>
  <tr>
    <td>Utiliser les mêmes paramètres d’analyse pour d’autres données</td>
    <td>Préréglage d’analyse<br><b>Enregistrer un préréglage</b>, <b>Charger un préréglage</b></td>
    <td><code>.json</code></td>
    <td>Méthode d’analyse, unité de calcul, taille des imagettes, pas de grille, zone de recherche, paramètres de l’image de référence, ROI, plage d’images, fréquence d’images, échelle, étapes de prétraitement des images, paramètres de correction et de déformation, paramètres du filtre temporel, points épinglés et choix effectués dans <b>Champ</b>, <b>Palette de couleurs</b> et <b>Style de rendu</b>. Les données d’entrée et les résultats ne sont pas inclus.</td>
  </tr>
  <tr>
    <td>Analyser les valeurs dans des logiciels externes</td>
    <td><b>CSV par imagette</b></td>
    <td><code>.csv</code></td>
    <td>Valeurs des composantes sélectionnées pour chaque imagette et chaque image. §11.4</td>
  </tr>
  <tr>
    <td>Rouvrir les résultats dans SHINARI-2D, ou interrompre le travail et le reprendre plus tard</td>
    <td>Projet<br><b>Enregistrer sous</b>, <b>Enregistrer</b>, <b>Ouvrir un projet</b></td>
    <td><code>.dicproj</code></td>
    <td>Paramètres d’analyse, résultats, résultats calculés correspondant aux paramètres actuels, image de référence, chemin vers les données d’entrée et paramètres d’affichage. Les données d’entrée elles-mêmes ne sont pas incluses. §12.2</td>
  </tr>
</table>
<p>En mode laboratoire, les préréglages d’analyse enregistrent également les valeurs des champs du mode laboratoire.</p>
<p>Si un préréglage d’analyse contient une valeur inutilisable, seul cet élément est ignoré\u00a0; la raison et la valeur utilisée à la place sont affichées pour chaque élément après le chargement. Toutefois, si <b>Méthode d’analyse</b>, <b>Imagette</b> ou <b>Pas de grille</b> est illisible (ou, en analyse par lots, si un élément sans champ à l’écran contient une valeur inutilisable), le préréglage n’est pas chargé du tout et la raison est affichée.</p>

<h3>12.1 Enregistrer et charger des projets</h3>
<h4>Enregistrement</h4>
<ul>
  <li>Utilisez <b>Enregistrer sous</b> ou <span class="key">Ctrl</span>+<span class="key">Maj</span>+<span class="key">S</span> pour choisir une destination. Une fois la destination définie, <b>Enregistrer</b> et <span class="key">Ctrl</span>+<span class="key">S</span> enregistrent dans le même fichier. Tant qu’aucune destination n’est définie, le nom de fichier par défaut est celui de l’entrée analysée.</li>
  <li>Un projet ne peut être enregistré que si des résultats d’analyse existent.</li>
  <li>Toute la fenêtre est verrouillée jusqu’à la fin de l’enregistrement.</li>
  <li>Même <b>Enregistrer</b> nécessite suffisamment d’espace libre sur le lecteur de destination pour la totalité du nouveau projet. Le projet est d’abord écrit dans un fichier temporaire, qui remplace ensuite le projet existant\u00a0; ce dernier est donc conservé si l’enregistrement échoue en cours de route.</li>
  <li>Si l’espace vient à manquer, ne supprimez pas le projet existant dans le dossier de destination. Supprimez d’autres fichiers dont vous n’avez plus besoin ou utilisez <b>Enregistrer sous</b> pour choisir un emplacement disposant d’espace libre.</li>
</ul>
<p>Pendant l’enregistrement ou le chargement d’un projet ou d’un préréglage, ou pendant l’écriture d’un <b>CSV par imagette</b>, un indicateur de progression recouvre la vue. Si SHINARI-2D semble ne pas répondre pendant son affichage, le traitement est toujours en cours.</p>

<h4>Chargement</h4>
<ul>
  <li>Si les données d’entrée ne se trouvent pas au chemin enregistré, SHINARI-2D recherche un fichier ou un dossier de même nom à côté du projet.</li>
  <li>Si une boîte de dialogue <b>Projet endommagé</b> apparaît, rouvrez le projet à partir d’une sauvegarde.</li>
  <li>Lorsqu’un projet est ouvert, les autres applications ne peuvent pas modifier son fichier, et le déplacement ou le renommage de son dossier ou de ses dossiers parents peut échouer. La fermeture de l’onglet lève ces restrictions.</li>
  <li>Les résultats sont chargés même si un paramètre enregistré est inutilisable dans cette version. Les éléments concernés sont affichés après le chargement. Toutefois, si les paramètres de prétraitement ne peuvent pas être restaurés, le chargement est annulé afin que les résultats ne soient pas décalés par rapport aux images.</li>
</ul>

<h4>Lorsque les données d’entrée sont introuvables</h4>
<p>Les résultats enregistrés sont restaurés même sans les données d’entrée. Cliquez sur <b>Afficher uniquement les résultats</b> dans la boîte de dialogue qui suit le chargement pour afficher, lire et exporter les résultats sans les images sources. Une image de référence enregistrée dans le projet sert d’arrière-plan\u00a0; à défaut, il n’y a pas d’arrière-plan (noir). Une nouvelle analyse et l’optimisation nécessitent les images sources. L’enregistrement du projet conserve l’emplacement mémorisé des images sources\u00a0: une fois remises en place ou localisées, elles sont de nouveau utilisables comme avant.</p>
<p>Si les données d’entrée ont été déplacées, choisissez leur nouvel emplacement avec <b>Localiser</b> dans cette boîte de dialogue, ou avec <b>Localiser les images sources</b> dans l’onglet <b>Entrée</b>. Si le type d’entrée, la taille des images, le type de pixel et l’image de référence correspondent et que le nombre d’images est suffisant, les images sources reviennent en arrière-plan et une nouvelle analyse devient possible, tandis que les résultats sont conservés. <b>Enregistrer</b> mémorise le nouvel emplacement.</p>

<h4>À la fermeture</h4>
<p>Dans la confirmation affichée à la fermeture d’un onglet ou de la fenêtre, <b>Oui</b> ferme sans enregistrer. <b>Non</b> vous ramène à votre travail.</p>

<h3>12.2 Contenu du projet et dossiers d’images traitées</h3>
<p>Un fichier <code>.dicproj</code> contient les fichiers ci-dessous.</p>
<table>
  <tr><th>Fichier</th><th>Condition d’inclusion et contenu</th></tr>
  <tr><td><code>project.json</code></td><td>Toujours. Paramètres d’analyse, chemin vers les données d’entrée, paramètres d’affichage et informations associées. Les paramètres d’affichage comprennent les valeurs minimale et maximale saisies pour la barre de couleurs, l’opacité, le seuil de corrélation et l’image affichée\u00a0; ils sont restaurés à la réouverture du projet. Ils ne sont pas inclus dans les fichiers de préréglage d’analyse. La sélection faite dans <b>Affichage</b> n’est pas enregistrée.</td></tr>
  <tr><td><code>results.npz</code></td><td>Toujours. Résultats bruts de toutes les images déformées.</td></tr>
  <tr><td><code>reference.npz</code></td><td>Lorsqu’une image de référence existe. Image de référence utilisée pour l’analyse.</td></tr>
  <tr><td><code>rematch_v3.npz</code></td><td>Lorsque l’analyse a utilisé le réappariement des images. Informations sur les candidats de réappariement, enregistrées séparément des résultats bruts. §15</td></tr>
  <tr><td><code>tfilter.npz</code> / <code>tfilter_rematch.npz</code></td><td>Lorsque le résultat correspond aux paramètres actuels. Résultat de l’application du filtre temporel à tous les résultats d’analyse. §16</td></tr>
  <tr><td><code>temporal_p.npz</code> / <code>temporal_p_rematch.npz</code> <b>[mode laboratoire uniquement]</b></td><td>Lorsque le résultat correspond aux paramètres actuels. Estimation temporelle pondérée par la corrélation. §17</td></tr>
  <tr><td><code>strain.npz</code></td><td>Lorsque le résultat correspond aux paramètres actuels. Champs de déformation calculés.</td></tr>
</table>
<div class="warn">Les données d’entrée telles que les vidéos et les séquences d’images ne sont pas intégrées au fichier <code>.dicproj</code>. Une nouvelle analyse, l’optimisation et l’affichage des images sources en arrière-plan nécessitent les données d’entrée. En plus du projet, conservez les éléments suivants.
<ul>
  <li>Les données d’entrée.</li>
  <li>Pour une analyse individuelle avec prétraitement des images, le dossier d’images traitées. Le projet mémorise ce dossier comme entrée à la place de l’entrée d’origine. Un projet enregistré par une analyse par lots mémorise l’entrée d’origine.</li>
  <li>Si une référence personnalisée provient d’un autre fichier ou dossier, la source de cette référence.</li>
</ul></div>

<h4>Dossiers d’images traitées</h4>
<p>Avec le prétraitement des images, les images traitées sont enregistrées à côté du fichier ou du dossier d’entrée, dans un dossier nommé
<code>&lt;nom de l’entrée&gt;_preprocessed_&lt;code de 12 caractères&gt;</code>. La ligne d’état «\u00a0Prétraitement terminé\u00a0: …\u00a0» dans l’onglet <b>Prétraitement</b> indique l’emplacement du dossier.</p>
<ul>
  <li><b>Suppression automatique</b>\u00a0: à la prochaine exécution du prétraitement pour la même entrée, les anciens dossiers d’images traitées de cette entrée sont automatiquement supprimés. SHINARI-2D conserve le dossier utilisé par cette exécution, les trois dossiers les plus récents, les dossiers créés ou modifiés au cours des 24\u00a0dernières heures et les dossiers en cours d’utilisation.</li>
  <li><b>Conservation à long terme</b>\u00a0: copiez le dossier que vous souhaitez conserver, avec le projet, dans un dossier autre que celui qui contient l’entrée. Un dossier placé à côté du projet est retrouvé par son nom lors du chargement du projet.</li>
  <li><b>Recréation d’un dossier</b>\u00a0: si l’entrée d’origine reste au même emplacement, ouvrez-la et exécutez le prétraitement des images avec les mêmes paramètres pour recréer un dossier de même nom.</li>
</ul>
<p>Lorsqu’un projet utilise un dossier d’images traitées comme entrée et que vous lancez l’analyse avec <b>Prétraiter les images</b> activé, le comportement dépend de l’entrée d’origine et de l’état du dossier.</p>
<table>
  <tr><th>État</th><th>Comportement</th></tr>
  <tr><td>L’entrée d’origine existe et le dossier d’images traitées est ouvert à l’emplacement où il a été créé</td><td>Le prétraitement est exécuté sur l’entrée d’origine.</td></tr>
  <tr><td>Le dossier d’images traitées a été copié ou déplacé vers un autre emplacement (même si l’entrée d’origine existe encore)</td><td>Le dossier lui-même est traité comme l’entrée. Si les paramètres de prétraitement correspondent à ceux utilisés pour le créer et si son contenu correspond aux informations consignées, il est analysé tel quel. Si les paramètres diffèrent, l’analyse ne démarre pas. Désactivez <b>Prétraiter les images</b> ou ouvrez l’entrée d’origine. Si son contenu ne correspond pas aux informations consignées, l’analyse ne démarre pas non plus. Ouvrez l’entrée d’origine ou copiez à nouveau le dossier en entier.</td></tr>
  <tr><td>L’entrée d’origine est absente et les paramètres de prétraitement correspondent à ceux utilisés pour créer le dossier</td><td>Le dossier est analysé tel quel.</td></tr>
  <tr><td>L’entrée d’origine est absente et les paramètres de prétraitement diffèrent</td><td>L’analyse ne démarre pas. Désactivez <b>Prétraiter les images</b> ou ouvrez l’entrée d’origine.</td></tr>
  <tr><td>L’entrée d’origine est absente et le contenu du dossier ne correspond pas aux informations consignées lors de sa création ou ne peut pas être vérifié</td><td>L’analyse ne démarre pas. Ouvrez l’entrée d’origine ou copiez à nouveau le dossier complet.</td></tr>
</table>
<p>Lorsqu’une image de référence est construite à partir d’un autre fichier ou dossier, les mêmes conditions s’appliquent à la source de référence.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-13"></a>
<h2>13. Modes d’affichage</h2>
<p>Sous <b>Affichage</b> dans le volet droit, choisissez l’état des résultats d’analyse à représenter et la forme de leur affichage. La cartographie brute est sélectionnée par défaut. Changer de mode d’affichage ne modifie ni les résultats d’analyse ni l’état de <b>Appliquer la correction</b>.</p>
<table>
  <tr><th>Mode d’affichage</th><th>Éléments affichés</th><th>Utilisation</th></tr>
  <tr><td><b>Cartographie</b><br><b>Cartographie (avant correction)</b></td><td>Résultats bruts, colorés selon la grandeur sélectionnée sous <b>Champ</b>.</td><td>Vérifier la qualité de l’analyse et le bruit. La structure locale que la correction supprimerait reste visible.</td></tr>
  <tr><td><b>Cartographie (après correction)</b></td><td>Résultats corrigés. §15</td><td>Vérifier les résultats après suppression des pointes aberrantes. Passer à la cartographie brute pour comparer l’effet de la correction.</td></tr>
  <tr><td><b>Cartographie (après filtrage)</b></td><td>Résultats de l’application du filtre temporel à tous les résultats d’analyse. S’ils n’ont pas encore été calculés, ils le sont lorsque vous sélectionnez ce mode. §16</td><td>Comparer aux résultats non filtrés les résultats dont le scintillement entre images est réduit.</td></tr>
  <tr><td><b>Cartographie (estimation temporelle pondérée par la corrélation)</b> <b>[mode laboratoire uniquement]</b></td><td>Résultats de l’estimation temporelle pondérée par la corrélation. §17</td><td>Passer à la cartographie brute pour comparer le même instant avant et après estimation.</td></tr>
  <tr><td><b>Centre de l’imagette (position suivie)</b></td><td>Une croix à chaque position suivie brute. La couleur de la croix indique la valeur de corrélation. §14</td><td>Repérer les valeurs aberrantes qui s’écartent des imagettes voisines.</td></tr>
  <tr><td><b>Centre de l’imagette (après correction)</b></td><td>Une croix à chaque position suivie corrigée.</td><td>Vérifier quels points ont été déplacés par la correction.</td></tr>
  <tr><td><b>Vecteurs de déplacement</b></td><td>Déplacements sous forme de flèches\u00a0: déplacement corrigé lorsque <b>Appliquer la correction</b> est activé, déplacement brut lorsque l’option est désactivée. Le §14 décrit les couleurs des flèches.</td><td>Vérifier la direction et l’amplitude du déplacement.</td></tr>
</table>
<p>L’option de cartographie brute s’appelle <b>Cartographie</b> lorsque <b>Appliquer la correction</b> est désactivé et <b>Cartographie (avant correction)</b> lorsqu’il est activé.</p>
<p>Les options ci-dessous n’apparaissent dans la liste <b>Affichage</b> que lorsque leurs conditions sont remplies. Si le mode d’affichage sélectionné disparaît de la liste, la vue change comme indiqué dans la colonne de droite du tableau.</p>
<table>
  <tr><th>Option</th><th>Présente lorsque</th><th>Vue après sa disparition de la liste</th></tr>
  <tr><td><b>Cartographie (après correction)</b></td><td><b>Appliquer la correction</b> est activé</td><td>La cartographie brute</td></tr>
  <tr><td><b>Centre de l’imagette (après correction)</b></td><td><b>Appliquer la correction</b> est activé</td><td><b>Centre de l’imagette (position suivie)</b></td></tr>
  <tr><td><b>Cartographie (après filtrage)</b></td><td>Au moins un filtre temporel est activé (si le filtre passe-bas est activé, <b>Fréquence d’images [fps]</b> doit aussi être définie)</td><td><b>Cartographie (après correction)</b> lorsque <b>Appliquer la correction</b> est activé, la cartographie brute lorsqu’il est désactivé</td></tr>
  <tr><td><b>Cartographie (estimation temporelle pondérée par la corrélation)</b> <b>[mode laboratoire uniquement]</b></td><td>Le résultat de <b>Lancer l’estimation temporelle</b> correspond aux paramètres actuels</td><td>La cartographie brute</td></tr>
</table>
<p>Dans tous les modes d’affichage, le survol d’un point de mesure dans la vue affiche sa position, son déplacement, la valeur du champ sélectionné et sa valeur de corrélation dans la barre d’état. Lorsque <b>Échelle mm/px</b> est renseignée, le déplacement est également affiché en mm.</p>

<h3>13.1 Sélection du champ</h3>
<p>Sous <b>Champ</b>, choisissez la grandeur représentée par la cartographie. Ce sélecteur apparaît uniquement dans les modes d’affichage par cartographie. Les neuf éléments sont Exx, Eyy, Exy, ε1, ε2, θ_p, Corrélation, U et V. Exx et Eyy sont les déformations normales selon x et y, Exy est la déformation de cisaillement, ε1 et ε2 sont les déformations principales maximale et minimale, et θ_p est l’angle de l’axe principal.</p>
<p>En mode laboratoire, la sélection de <b>Linéarisée</b> et l’activation de <b>Mode d’incompressibilité</b> ajoutent des éléments tels que la déformation hors plan. Le §18 décrit ces éléments.</p>
<div class="tip"><b>Coordonnées, signes et unités</b>\u00a0: l’origine de l’image se trouve en haut à gauche\u00a0; x est orienté vers la droite et y vers le bas. U et V sont les déplacements selon x et y, en px. Exx, Eyy et Exy sont les composantes de la mesure de déformation sélectionnée selon ces axes et sont sans dimension. Pour la mesure <b>Linéarisée</b>, <code>Exx=∂U/∂x</code>, <code>Eyy=∂V/∂y</code> et <code>Exy=(∂U/∂y+∂V/∂x)/2</code>. Exy est la composante tensorielle de cisaillement, une grandeur différente du glissement <code>γxy=2Exy</code>. θ_p est l’angle de l’axe de la déformation principale maximale ε1, mesuré de +x vers +y, en degrés de −90° à 90°\u00a0; les deux extrémités décrivent le même axe. Comme y est orienté vers le bas, les angles positifs apparaissent dans le sens horaire sur l’image. La direction de l’axe principal ne peut pas être interprétée là où ε1 et ε2 sont égaux ou presque égaux.</div>

<h3>13.2 Mesure de déformation</h3>
<p>Sous <b>Mesure de déformation</b>, choisissez la mesure utilisée pour calculer la déformation. La valeur par défaut est <b>Linéarisée</b>. Ce sélecteur apparaît dans l’onglet <b>Analyse</b> et dans les commandes du volet droit. Dans le tableau, <code>F = I + ∇u</code> est le gradient de la transformation.</p>
<table>
  <tr><th>Mesure de déformation</th><th>Définition</th><th>Propriétés</th></tr>
  <tr><td><b>Linéarisée</b></td><td><code>ε = ½(∇u + ∇uᵀ)</code></td><td>Partie symétrique du gradient de déplacement, pour les petites déformations. Une grande rotation rigide se traduit par une déformation apparente.</td></tr>
  <tr><td><b>Green-Lagrange</b></td><td><code>E = ½(FᵀF − I)</code></td><td>Déformation finie définie dans la configuration de l’image de référence. Invariante par rotation rigide.</td></tr>
  <tr><td><b>Logarithmique</b></td><td><code>E = ½ ln(FᵀF)</code></td><td>Déformation finie dont les valeurs principales sont les logarithmes des allongements principaux, également appelée déformation vraie ou de Hencky. Invariante par rotation rigide.</td></tr>
</table>
<p>Pour des résultats présentant une grande déformation ou rotation, utilisez <b>Green-Lagrange</b> ou <b>Logarithmique</b>. Si vous changez de mesure après l’analyse, la déformation est recalculée sans nouvelle analyse.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-14"></a>
<h2>14. Seuil de corrélation et coloration</h2>
<p><b>Seuil de corrélation</b> définit la valeur qui sépare les corrélations élevées des corrélations faibles à l’écran. Réglez-la avec le curseur ou le champ de saisie dans le volet droit. La valeur par défaut est 0,50. Modifier le seuil change les couleurs indiquées dans le tableau suivant et le résumé décrit plus bas. Les valeurs d’analyse restent identiques et aucun point n’est rejeté ni corrigé.</p>
<table>
  <tr><th>Affichage</th><th>Points sous le seuil</th><th>Points au seuil ou au-dessus</th></tr>
  <tr><td>Croix des centres d’imagettes</td><td><span class="bad">Rouge</span>. Les points dont les valeurs sont manquantes sont également rouges.</td><td>Une échelle continue du <span class="mid">jaune</span> au <span class="good">vert</span> selon la valeur de corrélation.</td></tr>
  <tr><td>Flèches de déplacement</td><td>Gris</td><td><span class="mid">Jaune</span></td></tr>
</table>
<p>Le résumé apparaît sous les commandes du volet droit. Par exemple, «\u00a0Corrélation\u00a0: 234 / 256 ≥ seuil (91.4\u00a0%) @ 0.50 | moyenne 0.9123\u00a0» signifie que 234 points sur 256 ont une valeur de corrélation supérieure ou égale à 0,50 et que la moyenne est de 0,9123. Le dénominateur du pourcentage comprend tous les points de mesure, y compris ceux dont les valeurs sont manquantes. La moyenne porte sur les valeurs de corrélation finies. Par exemple, lorsqu’un appariement IC-GN est rejeté, une corrélation enregistrée à zéro entre dans la moyenne même si le déplacement est manquant.</p>
<p>Une valeur de corrélation élevée indique une concordance des motifs, mais ne garantit pas l’exactitude du déplacement ou de la déformation.</p>
<p>En mode laboratoire, les résultats muDIC n’ont pas de valeurs de corrélation par point\u00a0; ces couleurs et ce résumé ne s’appliquent donc pas. Le §8 indique la couleur des croix.</p>
<div class="tip">Si de nombreux points présentent une faible corrélation, essayez les actions suivantes.
<ul>
  <li>Augmentez la valeur d’<b>Imagette</b>.</li>
  <li>Élargissez la <b>Zone de recherche</b>.</li>
  <li>Revoyez le mouchetis.</li>
  <li>Réduisez la ROI.</li>
</ul></div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-15"></a>
<h2>15. Post-traitement / correction</h2>
<p>Dans le champ de déplacement, certains points peuvent être appariés au mauvais motif. L’affinement sous-pixel peut aussi introduire de la dispersion. Le groupe <b>Post-traitement / correction</b> de l’onglet <b>Analyse</b> détecte et remplace les valeurs aberrantes ou lisse tous les points. Activez <b>Appliquer la correction</b> pour l’utiliser. Cette option est désactivée par défaut.</p>
<p>Les paramètres de correction peuvent être modifiés après l’analyse. La correction modifie également la structure locale\u00a0; comparez donc avec la cartographie brute avant d’utiliser les valeurs corrigées.</p>
<p>La modification d’un paramètre de correction relance la correction de toutes les images. Pendant le calcul, «\u00a0Calcul en cours\u00a0» et sa progression («\u00a0Correction\u00a0: image n/N\u00a0») s’affichent en haut à gauche de la vue jusqu’à la fin. Lorsqu’une vue corrigée nécessite aussi la conversion vers la mesure de déformation sélectionnée, la progression de «\u00a0Conversion des déformations\u00a0» suit. Vous pouvez continuer à travailler pendant ce temps, et l’image affichée est calculée en premier.</p>

<h3>15.1 Déroulement du traitement</h3>
<p>Lorsque <b>Appliquer à</b> est réglé sur <b>Remplacer les valeurs aberrantes</b>, la correction se déroule dans cet ordre. Avec <b>Réajuster tous les points</b>, l’étape 1 est suivie directement de l’étape 4 pour chaque point.</p>
<ol>
  <li><b>Contrôle par la médiane du voisinage</b>
    <br>U et V sont contrôlés séparément. Le <b>résidu</b> d’un point est sa valeur moins la médiane de la fenêtre 3×3 qui l’entoure, point lui-même compris. L’<b>échelle locale des résidus</b> est une deuxième médiane 3×3 des résidus absolus, à laquelle s’ajoute 0,1\u00a0px. Le résidu absolu divisé par cette échelle est le <b>résidu normalisé</b>. Un point est considéré comme aberrant lorsque le résidu normalisé de U ou de V dépasse la valeur de <b>Seuil des valeurs aberrantes</b>, ou lorsque U ou V est manquant. Un contrôle supplémentaire au bord de la grille détecte les valeurs aberrantes alignées le long du bord.
    <br><i>Ce contrôle s’inspire de la méthode de la médiane du voisinage de Westerweel &amp; Scarano (2005), «\u00a0Universal outlier detection for PIV data\u00a0», Experiments in Fluids 39(6), 1096–1100. La méthode publiée utilise huit voisins sans le centre\u00a0; cette implémentation n’est donc pas le Universal Median Test ou le Normalized Median Test publié. La procédure de calcul de l’échelle locale des résidus diffère également de celle de l’écart absolu médian conventionnel (MAD). Les références des méthodes figurent dans le fichier <code>REFERENCES.md</code> fourni.</i></li>
  <li><b>Application des candidats de réappariement</b>
    <br>Si l’analyse comporte des candidats de réappariement, ils sont appliqués ensemble aux points signalés à l’étape 1. Sinon, le traitement passe à l’étape 4. Le réappariement des images, décrit ci-dessous, prépare les candidats.</li>
  <li><b>Nouveau contrôle de tous les points</b>
    <br>Chaque point du champ de déplacement mis à jour subit à nouveau le contrôle de l’étape 1.</li>
  <li><b>Remplacement par ajustement polynomial local</b>
    <br>Les valeurs aberrantes restantes sont remplacées à l’aide des valeurs valides classées comme normales par le dernier contrôle. Un polynôme à deux variables de degré N est ajusté par moindres carrés aux valeurs valides de la fenêtre <code>(2W+1)×(2W+1)</code> autour du point, et sa valeur au centre de la fenêtre devient celle du point. W est la valeur de <b>Rayon du voisinage</b> et N celle de <b>Degré du polynôme</b>.
    <br>Un point dont la fenêtre ne contient aucune valeur utilisable est <b>non résolu</b>\u00a0: son candidat de réappariement n’est pas utilisé et ses valeurs reviennent à celles d’avant correction. Une valeur manquante reste manquante.</li>
</ol>
<p>Le <b>réappariement des images</b> apparie à nouveau les points aberrants aux images pendant l’analyse afin de préparer des candidats de réappariement. Les valeurs aberrantes et manquantes de chaque image sont détectées avec la valeur de <b>Seuil des valeurs aberrantes</b> définie au début de l’analyse. Pour chacun de ces points, les pics de corrélation distincts les plus élevés, jusqu’à trois, sont calculés avec <b>IC-GN</b>. Le candidat ayant la valeur de corrélation la plus élevée est enregistré si cette valeur est supérieure à celle de l’appariement initial. Les candidats sont préparés même lorsque <b>Appliquer la correction</b> est désactivé\u00a0; ils sont donc utilisés si vous activez cette option après l’analyse.</p>
<p>Le réappariement des images s’exécute en mode laboratoire pour les analyses qui remplissent toutes les conditions suivantes. Le mode standard utilise toujours
<b>Estimation initiale incrémentale</b>\u00a0; il n’exécute donc pas le réappariement des images.</p>
<ul>
  <li><b>Méthode</b> dans le groupe <b>Affinement sous-pixel</b> est réglée sur <b>IC-GN</b>.</li>
  <li>L’analyse a été exécutée sur le CPU, et non sur le GPU.</li>
  <li><b>Estimation initiale incrémentale</b> est désactivée.</li>
</ul>
<p><b>Méthode d’analyse</b> doit également être réglée sur ZNCC, et l’analyse progressive, la corrélation incrémentale et la prédiction du mouvement global doivent être désactivées.</p>
<p>Lorsque la <b>Suppression des artefacts statiques</b> corrige des déplacements dans une image, les candidats de réappariement de cette image sont écartés. La correction ultérieure des valeurs aberrantes utilise les déplacements voisins. Si vous modifiez le <b>Seuil des valeurs aberrantes</b> après l’analyse et qu’un point non couvert par le réappariement devient aberrant, les candidats sont également écartés pour cette image. Pour préparer des candidats avec le nouveau seuil, relancez l’analyse.</p>

<h3>15.2 Paramètres</h3>
<table>
  <tr><th>Élément</th><th>Valeur par défaut</th><th>Description</th></tr>
  <tr><td><b>Seuil des valeurs aberrantes</b></td><td>2,00</td>
    <td>Seuil du résidu normalisé, et non une distance en px. Une valeur plus faible signale davantage de points.
        <br>1,50\u00a0: strict. Utilisez cette valeur pour des données comportant de nombreuses pointes.
        <br>2,00\u00a0: valeur de départ.
        <br>3,00\u00a0: permissif. Seules les valeurs extrêmes sont signalées.</td></tr>
  <tr><td><b>Degré du polynôme</b></td><td><b>2 — Quadratique local</b></td>
    <td>Degré du polynôme ajusté à l’étape 4.
        <br><b>0 — Moyenne locale</b>\u00a0: lissage le plus fort, avec une résolution plus faible.
        <br><b>1 — Plan local</b>\u00a0: conserve les déplacements linéaires.
        <br><b>2 — Quadratique local</b>\u00a0: conserve également la courbure.
        <br><b>3 — Cubique local</b>\u00a0: conserve également les variations de courbure, mais suit plus facilement le bruit des points voisins.</td></tr>
  <tr><td><b>Rayon du voisinage</b></td><td>2</td>
    <td>Rayon W de la fenêtre d’ajustement, en unités de pas de grille. La fenêtre contient <code>(2W+1)×(2W+1)</code> points\u00a0: la valeur 2 donne donc 5×5 points. Les valeurs plus élevées renforcent le lissage et suppriment les variations locales. Lorsqu’une fenêtre contient trop peu de valeurs valides, le degré est réduit pour ce point.</td></tr>
  <tr><td><b>Appliquer à</b></td><td><b>Remplacer les valeurs aberrantes</b></td>
    <td><b>Remplacer les valeurs aberrantes</b>\u00a0: remplace uniquement les points signalés par le dernier contrôle.
        <br><b>Réajuster tous les points</b>\u00a0: n’utilise aucun candidat de réappariement et applique l’ajustement polynomial local à tous les points. Le lissage est fort et supprime également les déformations locales. Essayez d’abord <b>Remplacer les valeurs aberrantes</b> et utilisez cette option uniquement pour stabiliser la déformation sur des données bruitées.</td></tr>
</table>

<h3>15.3 Valeurs corrigées</h3>
<ul>
  <li><b>Déformation</b>\u00a0: recalculée à partir du déplacement corrigé avec la mesure de déformation sélectionnée. En mode laboratoire, pour les résultats dont la <b>Source de la déformation</b> est réglée sur <b>Fonction de forme de l’imagette</b>, la déformation est calculée à partir des quatre gradients de déplacement aux points corrigés. <b>Remplacer les valeurs aberrantes</b> sélectionne les points selon leur déplacement (u, v). Un point dont seul le gradient présente un pic conserve sa valeur mesurée.</li>
  <li><b>Position suivie</b>\u00a0: position sur l’image de référence à laquelle s’ajoute le déplacement corrigé.</li>
  <li><b>Valeur de corrélation</b>\u00a0: un point qui conserve un candidat de réappariement jusqu’à la fin prend la valeur de corrélation de ce candidat. Tous les autres points conservent leur valeur d’avant correction. La valeur de corrélation ne décrit pas la qualité d’un ajustement polynomial.</li>
  <li><b>Enregistrement</b>\u00a0: la correction est calculée pour l’affichage et ne remplace pas les résultats bruts enregistrés dans le fichier <code>.dicproj</code>.</li>
</ul>

<h3>15.4 Application de la correction et modes d’affichage</h3>
<p>Le §13 indique les résultats représentés par chaque mode d’affichage et la condition d’apparition de chaque option dans la liste.</p>
<p><b>Cartographie (après filtrage)</b> affiche le résultat du filtre temporel appliqué aux résultats corrigés lorsque <b>Appliquer la correction</b> est activé, et aux résultats bruts lorsqu’il est désactivé. Si vous activez ou désactivez <b>Appliquer la correction</b>, ou modifiez un paramètre de correction, le résultat filtré doit être recalculé. Lorsque <b>Cartographie (après filtrage)</b> est affichée, il est recalculé automatiquement\u00a0; sinon, il est calculé la prochaine fois que vous la sélectionnez ou que vous cliquez sur <b>Appliquer à tous les résultats d’analyse</b>.</p>
<p>La courbe du graphique de série temporelle suit le mode d’affichage\u00a0: <b>Après correction</b> dans les modes qui représentent les résultats corrigés, <b>Données d’origine</b> dans ceux qui représentent les résultats bruts. Si toutes les courbes du graphique, par exemple <b>Après correction</b> et <b>Après filtrage</b>, sont désactivées, celui-ci représente les <b>Données d’origine</b>, sans correction ni filtre temporel.</p>

<div class="tip">Commencez avec les valeurs par défaut. Si des pointes subsistent dans la cartographie, ajustez les paramètres d’un cran à la fois, par exemple en portant la valeur de <b>Rayon du voisinage</b> à 3. Si le résultat est trop lissé, réduisez la valeur de <b>Rayon du voisinage</b> et comparez avec la cartographie brute. Réduire la valeur de <b>Degré du polynôme</b> supprime la capacité à représenter la courbure\u00a0; ne réduisez donc pas cette valeur pour atténuer le flou.</div>

<div class="warn">La correction et le filtre temporel ne restaurent pas toujours un résultat dont le suivi s’est déplacé vers un autre motif.</div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-16"></a>
<h2>16. Filtre temporel</h2>
<p>Le <b>Post-traitement / correction</b> agit spatialement dans chaque image\u00a0; il ne peut donc pas supprimer le scintillement entre les images. Le <b>Filtre temporel</b> applique les filtres sélectionnés, l’un après l’autre, à la série temporelle de chaque point de mesure et supprime les pointes et le bruit haute fréquence.</p>
<p>Chaque filtre atténue ou remplace aussi les changements brefs réels et les déformations locales. Comparez les résultats avant et après filtrage.</p>

<h3>16.1 Types de filtres et ordre d’application</h3>
<p>Les filtres sélectionnés sont appliqués dans l’ordre du tableau, de haut en bas.</p>
<table>
  <tr><th>Filtre</th><th>Traitement</th><th>Paramètres</th></tr>
  <tr><td><b>Filtre de Hampel (valeurs aberrantes)</b></td><td>Détecte comme pointes les valeurs éloignées de la médiane glissante dans la fenêtre et les remplace par cette médiane. La largeur de détection est le seuil σ multiplié par un paramètre d’échelle. Ce paramètre est égal à 1,4826 fois une seconde médiane glissante, celle des écarts absolus par rapport à la première médiane.</td>
      <td>Valeurs par défaut\u00a0: taille de fenêtre de 7\u00a0images, seuil de 3,0\u00a0σ. Si vous saisissez une taille de fenêtre paire, elle est augmentée de 1 pour devenir impaire.</td></tr>
  <tr><td><b>Filtre médian</b></td><td>Remplace chaque valeur par la médiane de sa fenêtre. Supprime les pointes isolées.</td>
      <td>Taille de fenêtre par défaut\u00a0: 5\u00a0images. Si vous saisissez une taille de fenêtre paire, elle est augmentée de 1 pour devenir impaire.</td></tr>
  <tr><td><b>Moyenne glissante</b></td><td>Remplace chaque valeur par la moyenne simple de sa fenêtre. Atténue les variations rapides.</td>
      <td>Taille de fenêtre par défaut\u00a0: 5\u00a0images. Avec une taille de fenêtre paire, le résultat est décalé d’une demi-image vers les images ultérieures.</td></tr>
  <tr><td><b>Filtre passe-bas</b></td><td>Supprime les changements plus rapides que la fréquence de coupure. Un filtre de Butterworth d’ordre 4 est appliqué dans les deux sens\u00a0: il n’y a donc pas de déphasage et l’ordre combiné est 8.</td>
      <td>Fréquence de coupure par défaut\u00a0: 100\u00a0Hz. Nécessite une valeur positive dans <b>Fréquence d’images [fps]</b> de l’onglet <b>Entrée</b>.</td></tr>
</table>
<p>Les valeurs manquantes sont remplacées par interpolation linéaire à partir des valeurs voisines uniquement pendant le calcul, puis redeviennent manquantes dans les résultats. Le filtre temporel nécessite des résultats d’analyse pour au moins trois images.</p>
<p><b>Fréquence d’échantillonnage</b>\u00a0: le filtre passe-bas utilise la fréquence d’échantillonnage définie au §11.2. L’aperçu dans le graphique de série temporelle utilise la valeur de <b>Fréquence d’images</b> du graphique divisée par l’intervalle entre les images analysées.</p>
<p><b>Lorsque la fréquence d’images n’est pas définie</b>\u00a0: si le filtre passe-bas est activé, <b>Cartographie (après filtrage)</b> n’est pas proposée, et <b>Appliquer à tous les résultats d’analyse</b>, l’exportation CSV filtrée de l’analyse par lots et l’exportation <b>CSV par imagette</b> avec l’état <b>Après filtrage</b> ne peuvent pas être exécutés. L’aperçu dans le graphique de série temporelle applique uniquement les filtres autres que le filtre passe-bas. Saisissez une valeur positive dans <b>Fréquence d’images [fps]</b> ou désactivez le filtre passe-bas.</p>
<div class="warn"><b>Limite supérieure de la fréquence de coupure</b>\u00a0: la limite supérieure de la fréquence de coupure est de 99\u00a0% de la fréquence de Nyquist, qui vaut la moitié de la fréquence d’échantillonnage. Une valeur supérieure est ramenée à cette limite pour le calcul. L’état sous <b>Appliquer à tous les résultats d’analyse</b> devient alors «\u00a0⚠ appliqué avec une fréquence de coupure réduite\u00a0», et une ligne en dessous indique la fréquence de coupure réellement utilisée. La ligne d’état en bas du graphique de série temporelle prend la couleur d’avertissement.<br>
La valeur par défaut de 100\u00a0Hz est réduite chaque fois que la fréquence d’échantillonnage est inférieure à 202\u00a0Hz. Par exemple, une vidéo à 30\u00a0images par seconde analysée avec un intervalle entre images de 1 a une fréquence de Nyquist de 15\u00a0Hz\u00a0; le filtre utilise donc 14,85\u00a0Hz et ne lisse presque rien.</div>

<h3>16.2 Utilisation</h3>
<ol>
  <li>Dans le groupe <b>Filtre temporel</b> de l’onglet <b>Analyse</b>, activez les filtres nécessaires et réglez leurs valeurs.</li>
  <li>Pour essayer les paramètres sur une courbe, cliquez sur <b>Filtre temporel</b> à côté de <b>Réinitialiser la vue</b> dans le graphique de série temporelle. Le §27.2 explique comment ouvrir le graphique. Chaque modification des paramètres apparaît immédiatement sur la courbe affichée. Lorsque <b>Cartographie (après filtrage)</b> est affichée, tous les résultats d’analyse sont aussi recalculés.</li>
  <li>Dans <b>Affichage</b>, sélectionnez <b>Cartographie (après filtrage)</b>. Le calcul pour tous les résultats d’analyse démarre en arrière-plan\u00a0; s’il dure, «\u00a0Calcul en cours\u00a0» s’affiche en haut à gauche de la vue. Vous pouvez continuer à travailler pendant ce temps. Les résultats non filtrés restent affichés jusqu’à la fin du calcul, puis l’affichage change.</li>
  <li>Lancez la lecture de la séquence et comparez-la avec la cartographie brute ou <b>Cartographie (après correction)</b>.</li>
</ol>
<p>Pour préparer les valeurs de tous les résultats d’analyse sans changer l’affichage (pour que la courbe <b>Après filtrage</b> du graphique de série temporelle utilise les valeurs appliquées, ou pour les enregistrer dans un projet), cliquez sur <b>Appliquer à tous les résultats d’analyse</b> dans la fenêtre de paramètres de l’étape 2 ou dans l’onglet <b>Analyse</b>.</p>
<p><b>Calcul pour tous les résultats d’analyse</b>\u00a0: le filtre est appliqué au déplacement, les positions suivies sont mises à jour et la déformation est recalculée à partir du déplacement filtré. Les valeurs de corrélation ne changent pas. Les données d’entrée sont les résultats corrigés si <b>Appliquer la correction</b> est activé au début du calcul, et les résultats bruts dans le cas contraire. Les résultats corrigés calculés pour l’affichage sont utilisés, et le filtre démarre une fois toutes les images corrigées. En mode laboratoire, pour les résultats dont la <b>Source de la déformation</b> est réglée sur <b>Fonction de forme de l’imagette</b>, le filtre est aussi appliqué aux quatre gradients de déplacement enregistrés, et la déformation est calculée à partir de ces gradients.</p>
<p>L’aperçu dans le graphique de série temporelle filtre directement les valeurs de la courbe affichée. Les valeurs obtenues après <b>Appliquer à tous les résultats d’analyse</b> peuvent différer de l’aperçu. Vérifiez les valeurs appliquées avec la courbe <b>Après filtrage</b> du graphique ou avec <b>Cartographie (après filtrage)</b>.</p>
<p><b>Sortie</b>\u00a0: lorsque <b>Appliquer aussi aux résultats exportés</b> est activé, le filtre est appliqué aux fichiers CSV écrits automatiquement par l’analyse par lots, et <b>Après filtrage</b> devient le choix initial de <b>Données exportées</b> pour <b>CSV par imagette</b>.</p>
<p><b>Enregistrement</b>\u00a0: le tableau du §12.2 indique la condition d’enregistrement du résultat dans un projet.</p>
<p><b>État</b>\u00a0: «\u00a0✓ appliqué\u00a0» ou «\u00a0⚠ appliqué avec une fréquence de coupure réduite\u00a0» sous <b>Appliquer à tous les résultats d’analyse</b> signifie que le résultat correspond aux paramètres actuels. La modification du filtre temporel, de <b>Post-traitement / correction</b>, de <b>Fréquence d’images [fps]</b> ou des paramètres de calcul de la déformation affiche «\u00a0nouveau calcul nécessaire\u00a0». Lorsque <b>Cartographie (après filtrage)</b> est affichée, le résultat est recalculé automatiquement\u00a0; sinon, cliquez sur <b>Appliquer à tous les résultats d’analyse</b>.</p>

<h3>16.3 Réglages types</h3>
<table>
  <tr><th>Situation</th><th>Filtre à utiliser</th></tr>
  <tr><td>Fortes pointes dans les images où la CIN a échoué</td><td><b>Filtre de Hampel (valeurs aberrantes)</b>\u00a0: taille de fenêtre 7, seuil 3,0\u00a0σ</td></tr>
  <tr><td>Léger scintillement</td><td><b>Moyenne glissante</b>\u00a0: taille de fenêtre 5</td></tr>
  <tr><td>Bruit haute fréquence notable</td><td><b>Filtre passe-bas</b>\u00a0: commencez avec une fréquence de coupure comprise entre 1/10 et 1/20 de la fréquence d’échantillonnage</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-17"></a>
<h2>17. Estimation temporelle pondérée par la corrélation <b>[mode laboratoire uniquement]</b></h2>
<p>L’<b>estimation temporelle pondérée par la corrélation</b> estime à nouveau le déplacement brut à partir des valeurs aux instants voisins. Pour chaque point de mesure, SHINARI-2D ajuste une courbe lisse à l’évolution temporelle du déplacement dans la fenêtre temporelle et prend la valeur au centre de la fenêtre comme estimation.</p>
<p>Le poids de l’ajustement est le carré de la valeur de corrélation, et un instant dont la valeur de corrélation est inférieure ou égale à 0 n’est pas utilisé. Les valeurs éloignées de la courbe reçoivent aussi un poids plus faible.</p>
<p>Les données d’entrée sont la valeur de corrélation et le déplacement brut avant correction et filtrage temporel. Les résultats muDIC ne contiennent pas de valeurs de corrélation\u00a0; l’estimation ne peut donc pas être exécutée sur ces résultats.</p>
<p>Les positions suivies et la déformation sont recalculées à partir du déplacement estimé. Quelle que soit la <b>Source de la déformation</b>, la déformation est calculée à partir du champ de déplacement estimé.</p>
<p><b>Différence avec le filtre temporel</b>\u00a0: le filtre temporel du §16 applique les opérations sélectionnées à la série temporelle des valeurs, l’une après l’autre. L’estimation temporelle pondérée par la corrélation utilise aussi les valeurs de corrélation et ajuste le déplacement avec une courbe qui conserve les variations jusqu’à la fréquence de coupure.</p>

<h3>17.1 Emplacement et utilisation de base</h3>
<ol>
  <li>Choisissez <b>Paramètres &rarr; Mode d’analyse &rarr; Mode laboratoire</b>.</li>
  <li>Exécutez l’analyse CIN jusqu’à son terme.</li>
  <li>Dans le groupe <b>Estimation temporelle (mode laboratoire)</b> de l’onglet <b>Analyse</b>, activez <b>Utiliser l’estimation temporelle</b>.</li>
  <li>Saisissez les valeurs de <b>Fenêtre temporelle [images]</b> et de <b>Fréquence de coupure [Hz]</b>. Le §17.2 explique comment les choisir.</li>
  <li>Cliquez sur <b>Lancer l’estimation temporelle</b>. Si le bouton n’est pas disponible, la raison apparaît au-dessus.</li>
  <li>Lorsque l’état indique «\u00a0État\u00a0: Calcul terminé. …\u00a0», choisissez
      <b>Cartographie (estimation temporelle pondérée par la corrélation)</b> dans <b>Affichage</b> du panneau de droite.</li>
</ol>
<p>Après le calcul, la modification d’un paramètre utilisé pour le calcul, comme la fenêtre temporelle ou la fréquence de coupure, fait passer l’état à «\u00a0Les paramètres ont changé. Un nouveau calcul est nécessaire.\u00a0» La vue revient alors à la cartographie brute.</p>

<h3>17.2 Les deux paramètres et leurs compromis</h3>
<p>Choisissez la fenêtre temporelle et la fréquence de coupure en fonction de la fréquence d’images et des variations temporelles à conserver.</p>
<table>
  <tr><th>Paramètre</th><th>Valeur plus faible</th><th>Valeur plus élevée</th></tr>
  <tr><td><b>Fenêtre temporelle [images]</b><br>Un nombre impair supérieur ou égal à 3.</td>
    <td>Les changements courts restent visibles et la réduction du bruit est plus faible. Moins d’images à chaque extrémité conservent leur déplacement brut.</td>
    <td>L’estimation est plus stable et les changements courts réels sont atténués. Plus d’images à chaque extrémité conservent leur déplacement brut.</td></tr>
  <tr><td><b>Fréquence de coupure [Hz]</b><br>Gardez-la inférieure à la moitié de la fréquence d’échantillonnage.</td>
    <td>Seuls les changements lents restent visibles et la réduction du bruit est plus forte. Les changements rapides réels sont aussi atténués. Avec une valeur de 0\u00a0Hz, le déplacement dans la fenêtre est considéré comme constant.</td>
    <td>Les changements rapides restent visibles et la réduction du bruit est plus faible. Lorsque la valeur est proche de la moitié de la fréquence d’échantillonnage, l’estimation est presque identique au déplacement brut.</td></tr>
</table>
<p>Les deux paramètres déterminent le nombre <code>m</code> de composantes temporelles conservées dans l’estimation, selon la formule suivante. Le §11.2 définit la fréquence d’échantillonnage.</p>
<p><code>m = floor(2 × fenêtre temporelle × fréquence de coupure ÷ fréquence d’échantillonnage) + 1</code></p>

<h3>17.3 Conditions de conservation du déplacement brut</h3>
<p>Les points suivants conservent leur déplacement brut au lieu de l’estimation.</p>
<table>
  <tr><th>Élément concerné</th><th>Condition</th></tr>
  <tr><td>Début et fin de la série</td>
    <td><code>(fenêtre temporelle − 1)/2</code> images à chaque extrémité.</td></tr>
  <tr><td>Points sans suffisamment de valeurs</td>
    <td>Points dont la fenêtre contient moins de <code>m</code> images avec un déplacement fini et une valeur de corrélation positive.</td></tr>
  <tr><td>Points où l’estimation est trop éloignée</td>
    <td>Points où l’estimation est à plus de 2\u00a0px du déplacement brut.</td></tr>
  <tr><td>Points avec une valeur manquante</td>
    <td>Un point dont la valeur est manquante à l’instant considéré conserve cette valeur manquante.</td></tr>
</table>
<p>La déformation d’un point qui conserve son déplacement brut tient néanmoins compte des estimations aux points voisins.</p>
<p>La cartographie <b>Corrélation</b> conserve les valeurs issues de l’analyse et n’indique pas la fiabilité de l’estimation.</p>
<p>Dans les décomptes affichés sous le bouton, un point de mesure dans une image compte pour un échantillon.</p>
<div class="warn">
  L’estimation temporelle pondérée par la corrélation ne sélectionne pas à nouveau les positions appariées\u00a0; elle ne corrige donc pas un appariement erroné.
  Elle atténue aussi les changements brusques réels, comme un impact. Après le calcul, comparez le résultat à la cartographie brute et vérifiez les événements brusques, les zones où le mouchetis est de mauvaise qualité et les points de mesure comportant des valeurs manquantes.
</div>

<h3>17.4 Comparaison, enregistrement et exportation</h3>
<table>
  <tr><th>Opération</th><th>Résultat</th></tr>
  <tr><td>Comparer à l’écran</td>
    <td>Conservez le même <b>Champ</b> et la même plage de la barre de couleurs, puis alternez entre la cartographie brute et
        <b>Cartographie (estimation temporelle pondérée par la corrélation)</b>.</td></tr>
  <tr><td>Afficher les graphiques, exporter des images et des vidéos</td>
    <td>Lorsque <b>Cartographie (estimation temporelle pondérée par la corrélation)</b> est sélectionné, le graphique de série temporelle de l’imagette, les images du §11.3 et les vidéos du §11.2 utilisent l’estimation.</td></tr>
  <tr><td>Enregistrer un projet</td>
    <td>Une estimation calculée correspondant aux paramètres actuels est enregistrée dans le fichier <code>.dicproj</code> sous forme d’une série distincte des résultats bruts.</td></tr>
  <tr><td>Exporter <b>CSV par imagette</b></td>
    <td>Lorsqu’une estimation calculée correspond aux paramètres actuels, vous pouvez choisir
        <b>Estimation temporelle pondérée par la corrélation (calculée)</b> comme état des données exportées. §11.4</td></tr>
  <tr><td>Exécuter une analyse par lots</td>
    <td>Lorsque <b>Utiliser l’estimation temporelle</b> est activé dans les paramètres du mode laboratoire, l’estimation est enregistrée dans le fichier
        <code>.dicproj</code>. Les fichiers CSV issus de l’analyse par lots ne la contiennent pas.</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-18"></a>
<h2>18. Mode d’incompressibilité <b>[mode laboratoire uniquement]</b></h2>
<p>La CIN 2D mesure le déplacement et la déformation dans le plan à la surface de l’éprouvette. Si vous supposez un
<b>modèle incompressible</b>, dans lequel le volume local est conservé et le cisaillement hors plan est négligeable, SHINARI-2D peut calculer la déformation normale hors plan <code>ε_zz</code>. <code>ε_zz</code> est une estimation issue du modèle, et non une mesure. Dans les formules de ce chapitre, <code>ε_xx</code>, <code>ε_yy</code> et <code>ε_xy</code> correspondent à Exx, Eyy et Exy à l’écran.</p>
<p>Configurez le mode dans l’ordre suivant.</p>
<ol>
  <li>En mode laboratoire, réglez <b>Mesure de déformation</b> sur <b>Linéarisée</b>. Avec les autres mesures de déformation,
      <b>Mode d’incompressibilité</b> ne peut pas être activé.</li>
  <li>Dans le groupe <b>Incompressibilité</b> de l’onglet <b>Analyse</b>, activez <b>Mode d’incompressibilité</b>.</li>
  <li>Réglez <b>Formule</b> sur <b>Approximation linéaire</b> ou <b>Déformations finies</b>. Le §18.2 explique les deux formules.</li>
  <li>Choisissez un élément ajouté dans <b>Champ</b>.</li>
</ol>
<p>Le mode standard affiche aussi la déformation hors plan, mais uniquement lorsque les résultats enregistrés de l’exemple fourni sont affichés.</p>

<h3>18.1 Conditions d’utilisation</h3>
<p>Utilisez le mode d’incompressibilité uniquement lorsque les trois conditions suivantes sont réunies.</p>
<ul>
  <li>Le volume local est approximativement conservé pendant la déformation étudiée.</li>
  <li>Le cisaillement hors plan est négligeable.</li>
  <li>Des éléments indépendants confirment que la déformation de la surface mesurée est représentative de la déformation à l’intérieur du matériau.</li>
</ul>
<p>N’utilisez pas ce mode lorsque le volume local change en raison de l’ouverture ou de la fermeture de pores, d’un changement de phase, d’un endommagement, d’un changement de densité ou d’un transport de fluide.</p>
<div class="warn">
  Pour une éprouvette qui ne respecte pas cette hypothèse, <code>ε_zz</code> n’a pas de signification physique. Si vous ne savez pas si l’éprouvette est compressible, laissez le mode désactivé. Vérifiez la conservation du volume par une mesure tridimensionnelle de la déformation, une mesure de densité ou de volume, ou un modèle de matériau validé. Un essai de traction bidimensionnel seul ne permet pas de la vérifier.
</div>

<h3>18.2 Deux formules</h3>
<table>
  <tr><th>Formule</th><th>Définition</th><th>Domaine de validité</th></tr>
  <tr><td><b>Approximation linéaire</b></td>
    <td><code>ε_zz = −(ε_xx + ε_yy)</code><br>
    Déduite de la condition de déformation volumique nulle.</td>
    <td>Une approximation pour les petites déformations. Lorsque la déformation n’est pas petite, comparez le résultat avec celui de la formule
        <b>Déformations finies</b>.</td></tr>
  <tr><td><b>Déformations finies</b></td>
    <td><code>ε_zz = 1/det(F_2D) − 1</code><br>
    <code>F_2D = I + ∇u</code> est le gradient de la transformation dans le plan.</td>
    <td>Conserve le volume dans le modèle incompressible aux points où <code>det(F_2D) &gt; 0</code>.</td></tr>
</table>
<p><code>det(F_2D)</code> utilise des gradients issus de la même source de déformation que les déformations dans le plan. Aux points où
<code>det(F_2D)</code> est inférieur ou égal à <code>10⁻⁹</code>, le déterminant indique un effondrement ou une inversion de l’orientation, et
<b>ε_zz (finie)</b> est une valeur manquante.</p>

<h3>18.3 Comportement lorsque le mode est activé</h3>
<ul>
  <li>Avec <b>Approximation linéaire</b>, <b>ε_zz (linéaire)</b> et <b>γ_eq</b> sont ajoutés à la liste <b>Champ</b>.
      Avec <b>Déformations finies</b>, seul <b>ε_zz (finie)</b> est ajouté.</li>
  <li><b>CSV par imagette</b> contient les mêmes composantes supplémentaires sous <b>Déformations dérivées</b>. Le §11.4 les explique.</li>
  <li><code>ε_zz</code> et <code>γ_eq</code> sont calculés lors de leur affichage ou de leur exportation\u00a0; vous pouvez donc modifier
      <b>Mode d’incompressibilité</b> et <b>Formule</b> après l’analyse.</li>
</ul>

<h3>18.4 Déformation de cisaillement équivalente γ_eq</h3>
<p><b>γ_eq</b> est la déformation de cisaillement équivalente de von Mises du tenseur de déformation 3D complété par la valeur <code>ε_zz</code> de la formule
<b>Approximation linéaire</b>. Dans le modèle incompressible en petites déformations, elle sert à comparer les amplitudes de déformation d’un point à l’autre.</p>
<p><code>γ_eq = sqrt( 2(ε_xx² + ε_yy² + ε_zz²) + 4·ε_xy² )</code></p>
<p><code>ε_xy</code> est la composante tensorielle de cisaillement. Pour deux cas de déformation représentatifs, γ_eq prend les valeurs suivantes.</p>
<table>
  <tr><th>Déformation</th><th>Composantes de déformation</th><th>γ_eq</th></tr>
  <tr><td>Cisaillement pur</td><td><code>ε_xy = γ/2</code> avec les trois déformations normales nulles, où <code>γ</code> est la déformation de cisaillement au sens de l’ingénieur.</td><td><code>|γ|</code></td></tr>
  <tr><td>Déformation uniaxiale</td><td><code>ε_xx = ε</code> et <code>ε_yy = ε_zz = −ε/2</code>, où <code>ε</code> est la déformation axiale.</td><td><code>√3·|ε|</code></td></tr>
</table>
<p>γ_eq n’est jamais négatif\u00a0; il n’indique pas le sens du cisaillement et ne distingue pas la traction de la compression.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-19"></a>
<h2>19. Barre de couleurs</h2>
<p>La barre de couleurs est l’échelle qui associe les couleurs de la cartographie aux valeurs. Les autres modes d’affichage ne représentent pas une grandeur par couleur\u00a0; la barre de couleurs affiche donc «\u00a0(superposition désactivée)\u00a0». De même, <b>Barre de couleurs</b> et <b>Opacité</b> dans le panneau de droite n’apparaissent que dans les modes d’affichage de cartographie.</p>
<p>Pour changer les couleurs, cliquez sur <b>Options d’affichage</b> dans le panneau de droite et choisissez une palette dans <b>Palette de couleurs</b>.
La valeur par défaut est <b>Jet</b>.</p>
<p>Les limites initiales sont calculées séparément pour chaque champ à partir des résultats de la séquence. Une même couleur peut représenter des valeurs différentes selon le champ ou l’analyse. Pour comparer le même champ entre analyses, réglez <b>Min</b> et <b>Max</b> de <b>Barre de couleurs</b> aux mêmes valeurs dans chacune. Les valeurs saisies s’appliquent uniquement au <b>Champ</b> actuel.</p>

<p>En mode laboratoire, avec l’analyse progressive, la taille de l’imagette peut varier d’un point à l’autre dans une même image. Si ces tailles ont été enregistrées, survolez un point pour connaître la taille utilisée. muDIC ajuste la déformation de toute la région à partir de points de contrôle et n’utilise pas d’imagettes.</p>

<h3>19.1 Style de rendu</h3>
<p>Choisissez le mode de rendu de la cartographie dans <b>Style de rendu</b> du panneau de droite. La valeur par défaut est
<b>Interpolé (positions de référence)</b>.</p>
<table>
  <tr><th>Style de rendu</th><th>Entre les points de mesure</th><th>Position des couleurs</th></tr>
  <tr><td><b>Interpolé (positions de référence)</b></td><td>Interpolé.</td><td>Fixe aux positions de référence.</td></tr>
  <tr><td><b>Interpolé (positions suivies)</b></td><td>Interpolé.</td><td>Déplacé aux positions suivies.</td></tr>
  <tr><td><b>Par imagette (positions de référence)</b></td><td>Chaque valeur est affichée sans mélange.</td><td>Fixe aux positions de référence.</td></tr>
  <tr><td><b>Par imagette (positions suivies)</b></td><td>Chaque valeur est affichée sans mélange.</td><td>Déplacé aux positions suivies.</td></tr>
</table>
<p>Les images et vidéos exportées utilisent le style sélectionné.</p>
<p>Avec <b>Interpolé (positions suivies)</b>, la vue est dessinée plus grossièrement pendant que vous faites glisser le curseur sous l’image ou pendant la lecture\u00a0; les limites fines paraissent donc crénelées. Les images et vidéos exportées n’utilisent pas ce rendu plus grossier.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-20"></a>
<h2>20. Zoom et options d’affichage</h2>
<p>Zoomez et déplacez la vue avec la souris. <b>Réinitialiser la vue</b> et les paramètres des vecteurs et des croix se trouvent dans la fenêtre qui s’ouvre lorsque vous cliquez sur
<b>Options d’affichage</b> dans le panneau de droite.</p>
<table>
  <tr><th>Opération</th><th>Résultat</th></tr>
  <tr><td>Molette de la souris</td><td>Agrandit ou réduit la vue autour du curseur.</td></tr>
  <tr><td>Glisser avec le bouton gauche</td><td>Déplace la vue.</td></tr>
  <tr><td><b>Réinitialiser la vue</b></td><td>Rétablit le zoom et la position et ajuste l’image entière à la vue.</td></tr>
  <tr><td><b>Échelle des vecteurs</b></td><td>Facteur multiplicateur de la longueur des flèches de déplacement. La valeur par défaut est 10×.</td></tr>
  <tr><td><b>Un vecteur tous les N points</b></td><td>Dessine une flèche tous les <code>N</code> points dans chaque ligne et chaque colonne. Une valeur de 1 dessine toutes les flèches. La valeur par défaut, <b>Auto</b>, utilise comme
      <code>N</code> le quotient arrondi de la taille d’imagette par le pas de grille.</td></tr>
  <tr><td><b>Afficher seulement les points dont le déplacement atteint le seuil</b>, <b>Déplacement minimal [px]</b></td>
    <td>Lorsque cette option est activée, seules les croix au centre des imagettes dont l’amplitude du déplacement atteint ou dépasse le seuil sont dessinées.</td></tr>
</table>

<h4>Préparation de l’affichage</h4>
<p>Après une analyse ou le chargement d’un projet, SHINARI-2D prépare les valeurs d’affichage en arrière-plan. Vous pouvez continuer à travailler pendant la préparation et les valeurs affichées ne changent pas.</p>

<h4>Limites de mémoire et de disque</h4>
<p>Dans <b>Options d’affichage</b>, réglez les limites de mémoire et de disque des valeurs d’affichage préparées.</p>
<table>
  <tr><th>Paramètre</th><th>Signification</th><th>Valeur par défaut</th><th>Prise d’effet d’une modification</th></tr>
  <tr><td><b>Cache mémoire d’affichage</b></td><td>Limite de mémoire pour les valeurs d’affichage conservées. Les valeurs qui ne tiennent pas en mémoire sont stockées temporairement sur disque pendant l’affichage.</td>
    <td><b>Auto</b>\u00a0: 25\u00a0% de la mémoire disponible, jusqu’à 4\u00a0Gio.</td><td>À la prochaine analyse ou au prochain chargement de projet</td></tr>
  <tr><td><b>Cache disque d’affichage</b></td><td>Limite de la taille totale des copies des valeurs d’affichage conservées pour accélérer le prochain affichage.
      Les copies sont stockées dans <code>output/view_*/display_cache/</code>.</td>
    <td>20\u00a0Gio</td><td>Une nouvelle limite prend effet immédiatement</td></tr>
</table>
<p>Lorsque la taille totale des copies dépasse la limite, les copies inutilisées les plus anciennes sont supprimées en premier.</p>
<p>Avec <b>Cache disque d’affichage</b> réglé sur <b>Ne pas conserver (0\u00a0Mio)</b>, aucune copie n’est conservée à partir de la prochaine analyse ou du prochain chargement de projet, et le chargement suivant recalcule les valeurs.</p>
<p>Après avoir quitté SHINARI-2D, vous pouvez supprimer manuellement les dossiers <code>display_cache</code>. Les résultats d’analyse ne sont pas perdus\u00a0; seule la prochaine préparation de l’affichage prend plus de temps.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-21"></a>
<h2>21. Résultats de l’optimisation</h2>
<p>L’écran des résultats <b>Comparaison des tailles d’imagette</b> s’ouvre à la fin de la comparaison des tailles d’imagette du §9. Utilisez-le pour vérifier la valeur recommandée et les autres candidats comparés, puis choisir la taille d’imagette pour l’analyse. Le §9.2 explique comment la recommandation est choisie.</p>
<p>Après l’avoir fermé, rouvrez-le avec le bouton du groupe <b>Résultats de l’optimisation</b> dans l’onglet <b>Optimisation</b>. Le bouton indique <b>Afficher la comparaison</b> après une comparaison et <b>Rapport des résultats</b> après l’ouverture d’une comparaison enregistrée.</p>

<h4>Contenu de l’écran des résultats</h4>
<table>
  <tr><th>Emplacement</th><th>Contenu</th></tr>
  <tr><td>En haut</td><td>Le nom de l’entrée, le nombre d’images et la zone de recherche utilisée pour la comparaison.</td></tr>
  <tr><td>Ligne de conclusion</td><td>La taille d’imagette recommandée ou recommandée à titre provisoire et sa justification, ou la raison pour laquelle aucune recommandation n’a été faite.</td></tr>
  <tr><td><b>Taille d’imagette à comparer</b></td><td>La liste de tous les candidats comparés, avec leur taux de réussite de l’analyse CIN.</td></tr>
  <tr><td>Graphique</td><td>Le taux de réussite de l’analyse CIN de chaque taille d’imagette. Cliquez sur un point pour choisir ce candidat. Un point creux représente un candidat pour lequel il n’a pas été possible de confirmer que la zone de recherche était suffisante\u00a0; la liste l’indique par «\u00a0(vérifier la zone de recherche)\u00a0».</td></tr>
</table>

<h4>Saisie de la valeur pour l’analyse</h4>
<p>La valeur recommandée n’est pas saisie automatiquement dans les paramètres d’analyse. Saisissez vous-même cette valeur, ou celle d’un autre candidat comparé, dans
<b>Imagette</b> de l’onglet <b>Analyse</b>. Le choix d’un candidat sur l’écran des résultats ne modifie pas les paramètres d’analyse.</p>

<h4>Lorsque les conditions changent après la comparaison</h4>
<p>Si vous modifiez des conditions telles que la plage d’images, la ROI, l’image de référence ou les paramètres d’analyse après la comparaison, l’écran des résultats et l’onglet <b>Optimisation</b> affichent «\u00a0Les paramètres ont changé depuis le calcul\u00a0». Le résultat affiché reflète les conditions au moment du calcul. Pour comparer dans les conditions actuelles, relancez l’optimisation.</p>

<h4>Enregistrement et ouverture</h4>
<p>À la fin de la comparaison, SHINARI-2D crée dans <code>output/simple_optimizer/</code> un dossier nommé d’après l’entrée et la date et l’heure, puis enregistre automatiquement <code>result.json</code>, <code>report.md</code> et <code>report.html</code>.
Si l’enregistrement automatique échoue, la barre d’état l’indique\u00a0; utilisez <b>Enregistrer en HTML</b> ou <b>Enregistrer en JSON</b> sur l’écran des résultats pour enregistrer à l’emplacement de votre choix.</p>
<p>Pour consulter une comparaison enregistrée, choisissez son fichier JSON avec <b>Ouvrir une comparaison enregistrée des tailles d’imagette</b> dans le menu Fichier. Une comparaison enregistrée sert uniquement à la consultation\u00a0: elle n’est pas vérifiée par rapport à l’entrée actuelle et ne modifie pas les paramètres d’analyse.</p>

<h4>Écran des résultats de la comparaison des traitements sous-pixel et spatiaux <b>[mode laboratoire uniquement]</b></h4>
<p>Après avoir fermé l’écran des résultats <b>Comparaison des traitements sous-pixel et spatiaux</b>, rouvrez-le avec <b>Afficher la comparaison</b> dans le groupe
<b>Comparaison des traitements sous-pixel et spatiaux</b> de l’onglet <b>Optimisation</b>. Le §9.3 explique les indicateurs et le §9.5 explique ce que chaque graphique regroupe.</p>
<table>
  <tr><th>Onglet</th><th>Contenu</th></tr>
  <tr><td><b>Méthode sous-pixel</b></td><td><b>Recommandation</b> et les graphiques <b>RMSE du déplacement [px]</b>,
      <b>Restitution d’amplitude du déplacement à courte longueur d’onde [%]</b> et <b>Taux d’échec de l’analyse CIN [%]</b>.</td></tr>
  <tr><td><b>Traitement spatial</b></td><td>Les graphiques <b>Erreur par rapport à la vérité terrain</b> et <b>Réponse aux courtes longueurs d’onde</b> pour chacun des onglets <b>Lissage du déplacement σ</b>, <b>Fenêtre de déformation N×N</b> et
      <b>Longueur d’onde à 90\u00a0% [px]</b>.</td></tr>
  <tr><td><b>Vérité terrain</b></td><td>La taille, la déformation maximale (vérité terrain) et le dénominateur de l’erreur des huit cas de déformation, le cas utilisé par chaque graphique et la forme de la déformation locale. La déformation maximale (vérité terrain) est le maximum de la norme de déformation <code>√(εxx²+εyy²+2εxy²)</code>.</td></tr>
</table>
<p>Un résultat portant la mention <b>Comparaison non terminée</b> ou <b>Inutilisable pour choisir les paramètres</b> en haut à droite ne sert pas à choisir les paramètres.</p>
<p>À la fin de la comparaison, SHINARI-2D enregistre automatiquement le rapport dans
<code>output/simple_optimizer/position_spatial_comparison/</code>. <b>Enregistrer le rapport HTML</b> et <b>Enregistrer en JSON</b> permettent de l’enregistrer à l’emplacement de votre choix. Pour consulter une comparaison enregistrée, utilisez <b>Ouvrir une comparaison enregistrée des traitements sous-pixel et spatiaux</b> dans le menu Fichier. Une comparaison enregistrée sert uniquement à la consultation et ne peut pas être utilisée pour lancer une nouvelle comparaison ou modifier les paramètres d’analyse.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>



<a name="sec-22"></a>
<h2>22. Barre d’état et menus</h2>
<p>La barre d’état en bas de la fenêtre affiche les éléments suivants.</p>
<table>
  <tr><th>Élément</th><th>Contenu</th></tr>
  <tr><td>Fichier</td><td>Le nom de l’entrée, le nombre d’images sélectionnées et le nombre total d’images.</td></tr>
  <tr><td>Unité de calcul</td><td>Le GPU ou le CPU utilisé pour la dernière analyse.</td></tr>
  <tr><td>Moteur</td><td>La méthode d’analyse sélectionnée.</td></tr>
  <tr><td>Journal</td><td>Le chemin du fichier journal. §28</td></tr>
</table>
<p>Le menu Fichier contient les principaux éléments suivants.</p>
<table>
  <tr><th>Élément</th><th>Action</th></tr>
  <tr><td><b>Ouvrir une vidéo / TIFF</b>, <b>Ouvrir un dossier d’images</b></td><td>Ouvrir les données d’entrée. §2</td></tr>
  <tr><td><b>Ouvrir une comparaison enregistrée des tailles d’imagette</b></td><td>Ouvre le fichier JSON d’une comparaison enregistrée des tailles d’imagette. §21</td></tr>
  <tr><td><b>Ouvrir une comparaison enregistrée des traitements sous-pixel et spatiaux</b> <b>[mode laboratoire uniquement]</b></td>
    <td>Ouvre le fichier JSON d’une comparaison enregistrée des traitements sous-pixel et spatiaux. §21</td></tr>
  <tr><td><b>CSV par imagette</b></td><td>La même commande que le bouton du même nom dans l’onglet <b>Exécution</b>. §11.4</td></tr>
  <tr><td><b>Enregistrer un préréglage</b>, <b>Charger un préréglage</b></td><td>Enregistrer ou charger un préréglage d’analyse. §12</td></tr>
  <tr><td><b>Enregistrer le projet</b>, <b>Enregistrer le projet sous (.dicproj)</b>, <b>Ouvrir un projet (.dicproj)</b></td>
    <td>Enregistrer ou ouvrir un projet, y compris les résultats d’analyse. §12</td></tr>
</table>
<p>La commande <b>Signaler un bogue ou demander une fonctionnalité</b> du menu Aide ouvre le formulaire de rapport dans l’onglet <b>Aide</b>. Le §26 explique le
menu Paramètres.</p>

<h3>22.1 Rapports de bogues et demandes</h3>
<p>Envoyez vos rapports de bogues, demandes de fonctionnalités et questions depuis le formulaire de l’onglet <b>Aide</b>. Vous n’avez besoin ni d’un navigateur ni
d’une connexion à Google.</p>
<ol>
  <li>Choisissez le type de rapport.</li>
  <li>Remplissez <b>Description (obligatoire)</b>. Remplissez les champs facultatifs si nécessaire.</li>
  <li>Pour joindre des images, cliquez sur <b>Ajouter des images</b> et sélectionnez-les. Vous pouvez joindre jusqu’à 3\u00a0images PNG ou JPEG, de 2\u00a0Mio maximum chacune
      et de 5\u00a0Mio au total.</li>
  <li>Cliquez sur <b>Envoyer</b> et attendez la confirmation de réception.</li>
</ol>
<p>Le rapport contient les informations saisies, les images sélectionnées et la version de SHINARI-2D. Les captures d’écran, journaux et données
 d’analyse ne sont jamais collectés automatiquement.</p>
<p>Cliquez sur <b>Annuler l’envoi</b> pour arrêter l’envoi. La suite dépend du résultat, comme indiqué ci-dessous.</p>
<table>
  <tr><th>Résultat</th><th>Suite</th></tr>
  <tr><td>Rapport reçu</td><td>Conservez le numéro de réception. Ne renvoyez pas le rapport, même si l’e-mail de notification est indiqué comme
      non confirmé.</td></tr>
  <tr><td>Envoi annulé ou échec de la connexion</td><td>Vos saisies sont conservées. Le rapport a peut-être été reçu\u00a0; renvoyez donc le même
      contenu pour vérifier l’état de réception.</td></tr>
</table>
<p>La fermeture de l’onglet de projet ou de SHINARI-2D supprime le brouillon\u00a0; conservez donc séparément une copie de ce dont vous avez besoin.</p>
<div class="warn">Vérifiez votre rapport avant de l’envoyer. Les métadonnées des images sont supprimées, mais les noms et données non publiées visibles dans
les images ne le sont pas. Si vous saisissez un nom ou une adresse e-mail de réponse, ces informations sont également envoyées au développeur. Les rapports et les images sont stockés
de manière privée dans un espace de stockage Google géré par le développeur et ne sont pas supprimés automatiquement. Une fois le rapport stocké, le service
envoie le rapport et les images par e-mail à l’adresse configurée par le développeur.</div>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-23"></a>
<h2>23. Prétraitement des images</h2>
<p>Le prétraitement des images ajuste leur luminosité et leur bruit avant l’analyse. Au lancement d’une analyse, chaque image de l’entrée passe par la liste <b>Étapes de traitement</b> de haut en bas, puis les images traitées sont analysées.</p>
<ol>
  <li>Dans l’onglet <b>Prétraitement</b>, choisissez une étape sous <b>Ajouter</b> et cliquez sur <b>+</b>.</li>
  <li>Réglez les champs de l’étape ajoutée selon vos images.</li>
  <li>Activez <b>Prétraiter les images</b>.</li>
  <li>Cliquez sur <b>Lancer l’analyse</b> dans l’onglet <b>Exécution</b>.</li>
</ol>
<p>Le prétraitement peut aussi modifier le motif réel des images\u00a0; comparez donc les résultats d’analyse avec et sans prétraitement.</p>

<h4>Étapes de traitement</h4>
<table>
  <tr><th>Étape</th><th>Action</th></tr>
  <tr><td><b>Correction de champ plat (I/I0)</b></td><td>Divise chaque image par l’image de champ plat (I0). L’image de champ plat est acquise sans éprouvette et sélectionnée dans <b>Image de champ plat (I0)</b>. Un pixel dont le rapport ne peut pas être calculé, par exemple lorsque la valeur du champ plat est 0, est fixé à 0. Ce 0 n’est pas une valeur mesurée.</td></tr>
  <tr><td><b>Densité optique (DO)</b></td><td>Calcule <code>OD = ln(B) − ln(max(I, floor))</code> à partir de l’image de fond B et de chaque image I. Sélectionnez une image ou un dossier de fond dans <b>Chemin de fond</b>. Pour un dossier, les images sélectionnées par <b>Indice début</b>, <b>Indice fin</b> et <b>Pas</b> sont moyennées. <b>Plancher</b> est la limite inférieure de la valeur du pixel avant le calcul du logarithme. Si le fond contient une valeur inférieure ou égale à 0 ou une valeur non finie, l’étape s’arrête sans traitement.</td></tr>
  <tr><td><b>Transformation logarithmique (Beer-Lambert)</b></td><td>Calcule le logarithme népérien de la valeur du pixel divisée par <b>Intensité de référence</b>. Un rapport inférieur à <b>Rapport minimal</b> est remplacé par cette limite. Le champ <b>Sens</b> sélectionne le signe.</td></tr>
  <tr><td><b>Suppression des pixels aberrants</b></td><td>Dans une seule image, remplace un pixel par la médiane locale lorsque son écart à cette médiane dépasse la valeur de <b>Seuil</b>. <b>Rayon [px]</b> définit la taille du voisinage et <b>Cible</b> sélectionne les points clairs, les points sombres ou les deux. <b>Seuil</b> utilise la même unité d’intensité que les images d’entrée. La valeur initiale 0,10 convient aux valeurs après transformation logarithmique\u00a0; augmentez-la selon l’intensité des images entières. Comme le test porte sur une seule image, un seuil faible peut aussi remplacer des points clairs ou sombres du mouchetis.</td></tr>
  <tr><td><b>Suppression temporelle des pixels aberrants</b></td><td>Remplace des pixels des images pour supprimer les points présents dans une seule image. Cette étape est distincte du <b>Filtre de Hampel (valeurs aberrantes)</b>, qui agit sur le déplacement après l’analyse. Seul un pixel plus clair que l’image précédente, l’image suivante et la médiane locale de la même image (dont la taille est définie par <b>Largeur médiane [px]</b>) de plus de <b>Seuil</b> + ⌊médiane ÷ <b>Diviseur de luminosité</b>⌋ est remplacé par la médiane locale (là où la médiane est négative, le terme de division vaut 0).<br><b>Cible</b> indique si les points sombres sont aussi traités. <b>Seuil</b> utilise la même unité d’intensité que les images d’entrée, et sa valeur initiale convient aux images entières d’environ 10\u00a0bits. Pour des images à valeurs entre 0 et 1, ou après <b>Densité optique (DO)</b>, une transformation logarithmique ou <b>Correction de champ plat (I/I0)</b>, abaissez-le selon la grandeur des valeurs.<br>La première et la dernière image ne peuvent pas être évaluées et restent inchangées. Avec <b>Moyenne temporelle</b>, placez cette étape avant elle. Dans une séquence où le motif se déplace d’environ 1\u00a0px ou plus par image, des pics du motif peuvent aussi être remplacés, et dans des images bruitées, des pics du bruit\u00a0; vérifiez-les avec <b>Pixels remplacés</b> dans l’aperçu et augmentez <b>Seuil</b> s’ils sont nombreux.</td></tr>
  <tr><td><b>Moyenne temporelle</b></td><td>Calcule la moyenne des images voisines. Le champ <b>Images</b> définit leur nombre, <b>Sens</b> sélectionne les images utilisées et <b>Pondération</b> choisit <b>Poids uniformes</b> ou <b>Pondération gaussienne</b>. Avec <b>Centré</b>, un nombre impair utilise autant d’images antérieures que postérieures autour de l’image courante, et un nombre pair utilise une image postérieure de plus. Au début et à la fin, seules les images disponibles sont moyennées. Lorsque la plage exportée est restreinte, les images hors de la plage servent encore à la moyenne. <b>Pondération gaussienne</b> est un flou gaussien temporel. <b>σ temporel [images]</b> définit son étendue\u00a0; réglez <b>Images</b> sur au moins 6σ+1. La moyenne réduit le bruit mais fait paraître les mouvements rapides plus petits. Pour une vibration de période 10\u00a0images mesurée sur des images synthétiques, il restait environ 37\u00a0% de l’amplitude avec 7\u00a0images en <b>Poids uniformes</b> et environ 96\u00a0% avec <b>Pondération gaussienne</b> à σ\u00a00,5.</td></tr>
  <tr><td><b>Flou gaussien</b></td><td>Applique un flou à chaque image. <b>Écart type σ [px]</b> définit la largeur du flou, c’est-à-dire l’écart type de la gaussienne.</td></tr>
  <tr><td><b>Soustraction du flou gaussien</b></td><td>Soustrait de chaque image une copie de cette image floutée par une gaussienne de grand σ. Les variations lentes d’intensité, comme un éclairage ou une épaisseur non uniformes, disparaissent et le contraste du mouchetis reste.<br><b>σ soustrait [px]</b> définit l’étendue du flou\u00a0; choisissez une valeur bien supérieure à la taille du mouchetis. Si <b>Direction du flou</b> vaut <b>Horizontale seule</b>, c’est l’image floutée le long des lignes seulement qui est soustraite, ce qui retire aussi les variations fines dans le sens vertical, comme des stries horizontales. Les composantes du mouchetis qui varient lentement le long des lignes sont soustraites avec elles : l’erreur sur le déplacement vertical est donc plus grande qu’avec <b>Deux directions</b>, et elle augmente lorsque <b>σ soustrait [px]</b> diminue. À moins d’environ 2σ des bords gauche et droit de l’image, l’erreur augmente lorsque l’image se déplace.<br><b>σ de lissage [px]</b> est un petit flou gaussien qui réduit le bruit de pixel\u00a0; la valeur initiale 0 n’applique aucun lissage. Utilisez-le pour les images bruitées. Sur des images synthétiques peu bruitées, une valeur de 1,2 a augmenté l’erreur de déplacement de 10 à 20\u00a0% lorsque <b>Méthode</b> vaut <b>Ajustement parabolique</b>, et l’a modifiée de quelques pour cent au plus avec <b>IC-GN</b>. Le §7 décrit ces méthodes.<br>Les valeurs traitées sont positives et négatives, centrées sur 0. Les images sans variations lentes d’intensité n’ont pas besoin de cette étape. <b>Fond basse fréquence retiré</b> dans l’aperçu montre l’image soustraite.</td></tr>
  <tr><td><b>Contraste local</b></td><td>Augmente le contraste local par égalisation adaptative d’histogramme à contraste limité (CLAHE). <b>Taille de la grille de tuiles</b> divise l’image en tuiles pour le traitement. Une <b>Limite de contraste</b> plus élevée amplifie aussi le bruit.</td></tr>
  <tr><td><b>Encodage DO 16\u00a0bit fixe</b></td><td>Enregistre la valeur traitée S en entier Q sur 16\u00a0bits dans des fichiers TIFF, en arrondissant décalage + échelle × S à l’entier le plus proche (les demis exacts vers l’entier pair)\u00a0: <code>Q = rint(décalage + échelle × S)</code>. Les valeurs initiales sont un décalage de 32\u00a0768 et une échelle de 4\u00a0096. <b>Décalage</b>, <b>Échelle</b>, <b>Compression TIFF</b>, <b>Conserver les noms d’origine</b> et <b>Écrire l’historique dans le TIFF</b> sont réglables. Seule <b>Plage d’affichage</b> peut suivre cette étape, et une étape ajoutée avec <b>Ajouter</b> est insérée avant elle. Elle est incompatible avec <b>Enregistrer en entiers sur 16\u00a0bits</b> de <b>Correction de champ plat (I/I0)</b>. Si Q sort de la plage 0–65\u00a0535 en un pixel, ou si une valeur n’est pas finie, l’étape s’arrête sans enregistrer.</td></tr>
  <tr><td><b>Plage d’affichage</b></td><td>Mesure le minimum et le maximum de la région spécifiée dans l’image sélectionnée par <b>Numéro d’image</b>. Les images sont numérotées à partir de 0. Si tous les champs de région sont réglés sur 0, l’image entière est mesurée. Les valeurs mesurées servent à l’affichage et aux fichiers AVI de contrôle et ne modifient pas les valeurs des pixels utilisées pour l’analyse. Lorsque les images sont converties en 8\u00a0bits pour l’analyse dans les conditions du §2.2, ces valeurs définissent la plage de conversion.</td></tr>
</table>
<p><b>Vues de comparaison et plage d’exportation dans la fenêtre de prétraitement\u00a0:</b> Uniquement lorsque <b>Soustraction du flou gaussien</b> ou <b>Suppression temporelle des pixels aberrants</b> est activée, le volet <b>Image traitée</b> affiche un sélecteur avec <b>Fond basse fréquence retiré</b> et <b>Pixels remplacés</b>. Lorsque les images exportées sont restreintes avec <b>Export (base\u00a01)</b> (<b>Plage d’images (base\u00a01)</b> pour le traitement par lots), les étapes temporelles utilisent encore des images hors de la plage. Pour des images de transmission aux rayons X, placez les étapes dans l’ordre <b>Suppression temporelle des pixels aberrants</b>, <b>Moyenne temporelle</b>, <b>Densité optique (DO)</b>, <b>Soustraction du flou gaussien</b>.</p>

<h4>Images traitées</h4>
<p>Les images traitées sont enregistrées sous forme de fichiers TIFF à virgule flottante sur 32\u00a0bits dans un dossier d’images traitées à côté de l’entrée. Avec <b>Enregistrer en entiers sur 16\u00a0bits</b> de <b>Correction de champ plat (I/I0)</b> ou avec <b>Encodage DO 16\u00a0bit fixe</b>, ce sont des fichiers TIFF à entiers sur 16\u00a0bits. La vidéo ou les images d’origine ne sont jamais modifiées. Pour une même entrée et les mêmes étapes de traitement, ces images sont réutilisées sans nouveau traitement. Le §12.2 explique le nom du dossier, sa suppression automatique et la manière de le conserver.</p>
<p>Avec <b>Encodage DO 16\u00a0bit fixe</b>, les fichiers TIFF du dossier d’images traitées et ceux écrits avec <b>Exporter ▾</b> et <b>Traitement par lots</b> dans la fenêtre de prétraitement contiennent des entiers sur 16\u00a0bits (compressés sauf si <b>Compression TIFF</b> vaut <b>Sans compression</b>). Une valeur enregistrée Q est reconvertie en valeur traitée par S = (Q − décalage) ÷ échelle\u00a0; avec les valeurs initiales, S = (Q − 32\u00a0768) ÷ 4\u00a0096. Les valeurs restituées sont arrondies par pas de 1 ÷ échelle. Lorsque <b>Écrire l’historique dans le TIFF</b> est activé, la formule est écrite dans <code>formula</code> de la balise ImageDescription de chaque fichier TIFF. Les fichiers TIFF numérotés écrits avec <b>Exporter ▾</b> ou <b>Traitement par lots</b> reçoivent aussi le décalage et l’échelle dans <code>.shinari_preprocess_manifest.json</code> du dossier de sortie, et gardent les noms de fichiers d’origine lorsque <b>Conserver les noms d’origine</b> est activé. Lorsqu’un tel dossier sert d’entrée et qu’une analyse est lancée avec l’option <b>Prétraiter les images</b> activée, une confirmation s’affiche pour éviter d’appliquer deux fois le même traitement.</p>
<p>Lorsque <b>Enregistrer en entiers sur 16\u00a0bits</b> est activé dans <b>Correction de champ plat (I/I0)</b>, les images traitées sont enregistrées sous forme de fichiers TIFF compressés à entiers sur 16\u00a0bits. Outre le dossier d’images traitées, cela s’applique aux fichiers TIFF écrits avec <b>Exporter ▾</b> et <b>Traitement par lots</b> dans la fenêtre de prétraitement. Chaque valeur enregistrée est le rapport à l’image de champ plat multiplié par un facteur, puis arrondi à l’entier. Le facteur est une puissance de deux fixée par le maximum de l’image de champ plat, et la fenêtre de prétraitement l’affiche à la fin d’une exportation ou de <b>Traitement par lots</b>. Le facteur est aussi écrit dans la balise ImageDescription de chaque fichier TIFF sous la clé <code>shinari_value_scale</code>. La valeur enregistrée divisée par le facteur donne le rapport à l’image de champ plat.</p>
<p>Pour retrouver la valeur de pixel d’origine, multipliez la valeur enregistrée par la valeur du champ plat au même pixel, divisez par le facteur et arrondissez. Utilisez l’image de champ plat sélectionnée dans <b>Correction de champ plat (I/I0)</b>. Pour vérifier qu’il s’agit de la même image, comparez <code>shinari_background_sha256</code> dans la balise ImageDescription au SHA-256 du fichier de l’image de champ plat. Les seuls pixels dont la valeur d’origine est irrécupérable sont ceux où la valeur du champ plat est inférieure ou égale à 0 ou non finie, et ceux dont le rapport, trop grand, est enregistré à la limite supérieure de 65\u00a0535. S’il y en a, leur nombre s’affiche à la fin d’une exportation et au lancement d’une analyse.</p>
<p><b>Enregistrer en entiers sur 16\u00a0bits</b> est utilisable lorsque l’entrée est constituée d’images en niveaux de gris à valeurs entières non signées de 16\u00a0bits au plus et que la seule autre étape activée est <b>Plage d’affichage</b>. Cette option n’est utilisable ni avec les vidéos ni avec les images en couleur. Le maximum de l’image de champ plat doit être inférieur ou égal à 16\u00a0220. Tant que l’option est désactivée et qu’une autre étape l’empêche, <b>Enregistrer en entiers sur 16\u00a0bits</b> n’est pas disponible, et le survol de la case en affiche la raison. Tant que l’option est activée et qu’une condition n’est pas remplie, la raison s’affiche sous <b>Enregistrer en entiers sur 16\u00a0bits</b>. Une exportation ou une analyse lancée dans cet état s’arrête en indiquant la raison, sans enregistrer de fichiers à virgule flottante sur 32\u00a0bits.</p>
<p>Dans un exemple d’images de transmission aux rayons X en 10\u00a0bits de 5120×1024\u00a0px, le facteur était de 1\u00a0024 et chaque image enregistrée occupait 3,95\u00a0Mio, soit environ un cinquième des 20,0\u00a0Mio occupés en virgule flottante sur 32\u00a0bits. Les fichiers 10\u00a0bits d’origine occupaient 6,25\u00a0Mio par image. Un pixel très clair dans l’image de champ plat augmente le facteur et agrandit les fichiers. Les valeurs d’analyse ne changent qu’en raison de l’arrondi des valeurs enregistrées. Dans cet exemple, la différence moyenne de déplacement était inférieure ou égale à 0,001\u00a0px. Comme les images étaient bruitées, la différence médiane sur les points de mesure était de 0,05\u00a0px, la même qu’en ajoutant aux images à virgule flottante sur 32\u00a0bits des variations aléatoires de la taille de l’arrondi. Aux points de mesure dont le coefficient de corrélation est faible, une valeur peut aussi varier fortement ou passer d’une valeur valide à une valeur manquante, ou l’inverse. La lecture des images compressées étant plus longue, l’analyse prenait 7–10\u00a0ms de plus par image, soit environ 2\u00a0% de plus au total sur le GPU et environ 0,2\u00a0% sur le CPU.</p>
<p>Les valeurs sont enregistrées en entiers sur 16\u00a0bits même pour des images 10\u00a0bits, car les valeurs enregistrées peuvent dépasser 1\u00a0023, le maximum sur 10\u00a0bits. Avec le facteur de 1\u00a0024 de cet exemple, le rapport dépasse 1 aux pixels plus clairs que l’image de champ plat, et la valeur enregistrée vaut 1\u00a0024 ou plus. La plus grande valeur enregistrée était de 2\u00a0391.</p>

<h4>Préréglages</h4>
<p><b>Enregistrer</b> enregistre les étapes de traitement sous forme de préréglage de prétraitement des images. La destination par défaut est <code>Presets</code> dans <code>User_Analysis_Output</code>. Pour charger un préréglage, choisissez un fichier avec <b>Charger un préréglage</b> ou faites votre choix dans la liste <b>Enregistrés ▾</b>.</p>
<p>La liste <b>Enregistrés ▾</b> et la liste <b>Paramètres enregistrés</b> de <b>Traitement par lots</b> affichent les préréglages de <code>Presets</code> et ceux du dernier dossier d’enregistrement lorsqu’il s’agit d’un autre dossier. Si les noms correspondent, le fichier du dernier dossier d’enregistrement est lu. Un dossier ouvert avec <b>Charger un préréglage</b> n’est pas ajouté aux listes.</p>
<p>Les préréglages de prétraitement des images sont des fichiers distincts des préréglages d’analyse. L’état activé ou désactivé de <b>Prétraiter les images</b> et les étapes de traitement sont aussi enregistrés dans les préréglages d’analyse et les projets.</p>

<h4>Fenêtre de prétraitement</h4>
<p><b>Ouvrir la fenêtre de prétraitement</b> ouvre une fenêtre distincte avec les étapes de traitement et l’entrée actuelles. Vous pouvez y comparer les images avant et après traitement, modifier les étapes et sélectionner une région de mesure en faisant glisser la souris. Les modifications apparaissent dans les deux fenêtres. Lancée seule avec <code>Start_Preprocess.bat</code>, la fenêtre de prétraitement s’ouvre avec une liste d’étapes vide.</p>
<p>Pendant une analyse ou une optimisation, <b>Ouvrir la fenêtre de prétraitement</b> et <b>Enregistrer</b> fonctionnent toujours, mais aucune des deux fenêtres ne permet de modifier les étapes de traitement ou de charger un préréglage.</p>

<h4>Exportation d’un AVI de contrôle</h4>
<p><b>Exporter ▾</b> et <b>Traitement par lots</b> dans la fenêtre de prétraitement peuvent aussi enregistrer les images traitées dans un AVI de contrôle. <b>Traitement par lots</b> traite plusieurs dossiers TIFF ensemble. Un AVI nécessite une étape <b>Plage d’affichage</b> activée.</p>
<p>La vitesse de lecture d’un AVI de contrôle est indépendante de la fréquence d’images lors de l’acquisition. <b>Exporter ▾</b> utilise toujours 30\u00a0images par seconde et <b>Traitement par lots</b> utilise <b>Vitesse de la vidéo de contrôle [images/s]</b>.</p>
<p>Exécutez <b>Traitement par lots</b> uniquement sur des séries dont les images ont la même taille. Les régions des étapes de traitement sont définies en positions de pixels\u00a0; une série dont les images sont trop petites pour une région n’est donc pas traitée.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-24"></a>
<h2>24. Analyse par lots</h2>
<p>L’analyse par lots traite plusieurs entrées avec les mêmes paramètres d’analyse. Ouvrez l’onglet <b>Analyse par lots</b> en haut de la fenêtre, puis procédez comme suit.</p>
<ol>
  <li>Choisissez un mode dans <b>Mode d’entrée</b>.</li>
  <li>Cliquez sur <b>Choisir</b> à côté du champ d’entrée et sélectionnez le dossier contenant les entrées. Les entrées trouvées apparaissent dans le tableau, à raison d’une tâche par ligne.</li>
  <li>Si nécessaire, modifiez les valeurs <b>FPS</b>, <b>Image de début</b>, <b>Image de fin</b> et <b>Intervalle entre images</b> dans chaque ligne.</li>
  <li>Vérifiez les paramètres d’analyse et les destinations.</li>
  <li>Cliquez sur <b>Lancer l’analyse par lots</b>.</li>
</ol>
<table>
  <tr><th><b>Mode d’entrée</b></th><th>Une tâche par</th></tr>
  <tr><td><b>Fichiers vidéo (AVI / MP4 / MOV / MKV)</b></td><td>Vidéo située directement dans le dossier parent</td></tr>
  <tr><td><b>Dossiers de séquences TIF (dossier parent → une tâche par sous-dossier)</b></td><td>Sous-dossier situé directement dans le dossier parent et contenant des images TIFF</td></tr>
  <tr><td><b>TIFF multipage (une tâche par fichier .tif/.tiff dans un dossier)</b></td><td>Fichier TIFF multipage situé directement dans le dossier. Un fichier à page unique est considéré comme une image d’une séquence et est ignoré.</td></tr>
</table>

<h4>Paramètres d’analyse</h4>
<p>Par défaut, l’analyse par lots utilise les paramètres actuels de l’onglet <b>Analyse individuelle</b>. <b>Charger depuis un fichier</b> charge un préréglage d’analyse pour l’analyse par lots uniquement. <b>Synchroniser avec l’analyse individuelle</b> rétablit les paramètres actuels de l’onglet <b>Analyse individuelle</b>.</p>

<h4>Tableau des tâches</h4>
<p><b>FPS</b> prend initialement la valeur lue dans le fichier vidéo, ou 0 pour les images TIFF. L’application du filtre temporel passe-bas à la sortie CSV exige une valeur FPS strictement positive pour chaque tâche.</p>
<p>Les numéros saisis dans <b>Image de début</b> et <b>Image de fin</b> commencent à 0, et l’image dont le numéro est indiqué dans <b>Image de fin</b> n’est pas analysée.</p>

<h4>Destinations</h4>
<p>Un projet est automatiquement enregistré dans <b>Destination des projets</b> à la fin de chaque tâche. Un fichier de même nom déjà présent dans ce dossier n’est pas écrasé\u00a0; le nouveau fichier reçoit un autre nom.</p>
<p>L’option <b>Enregistrer les CSV par imagette</b> est activée par défaut et enregistre sept composantes de déformation. Pour choisir d’autres valeurs, par exemple le déplacement ou la corrélation, décochez puis recochez la case pour ouvrir la fenêtre de sélection. Les composantes choisies s’affichent sous la case. La correction et les filtres temporels sont appliqués selon les paramètres utilisés. Aucun CSV n’est enregistré tant que <b>Destination des CSV par imagette</b> est vide ou que l’option <b>Enregistrer les CSV par imagette</b> est désactivée.</p>

<h4>Avec prétraitement des images</h4>
<p>Si <b>Prétraiter les images</b> est activé dans les paramètres utilisés, l’entrée de chaque tâche est aussi traitée avant l’analyse. Les projets enregistrés par l’analyse par lots font référence à l’entrée d’origine. Les dossiers d’images traitées sont soumis à la suppression automatique décrite au §12.2\u00a0; conservez donc les entrées d’origine pour une nouvelle analyse.</p>

<h4>Tâches en parallèle</h4>
<p>Le champ <b>Tâches en parallèle</b> définit le nombre d’entrées analysées simultanément. Sur le GPU, les tâches sont exécutées une par une. Lorsque la capacité du CPU ou la mémoire disponible est limitée, SHINARI-2D peut exécuter moins de tâches simultanément. L’état affiche le nombre réel et la raison.</p>

<h4>Échec et arrêt</h4>
<table>
  <tr><th>Situation</th><th>Comportement</th></tr>
  <tr><td>Échec du traitement parallèle sur CPU</td><td>L’état le signale. Les résultats partiels des tâches inachevées sont abandonnés et ces tâches redémarrent à leur <b>Image de début</b>.</td></tr>
  <tr><td>Échec de la lecture, de la vérification ou de l’enregistrement d’une entrée</td><td>Aucune nouvelle tentative. La tâche échoue. Aucun projet incomplet n’est enregistré. Les conditions d’enregistrement d’une plage lisible avec un avertissement sont les mêmes qu’au §2.2.</td></tr>
  <tr><td>Vous cliquez sur <b>Arrêter l’analyse par lots</b></td><td>Aucune nouvelle tentative. Les tâches terminées conservent leur état et leurs fichiers de sortie, et les tâches inachevées ne sont pas marquées comme terminées.</td></tr>
</table>
<p>Pour relancer une tâche ayant échoué, corrigez sa ligne et cliquez sur <b>Lancer l’analyse par lots</b>. Cette exécution analyse toutes les tâches du tableau, y compris celles qui ont réussi.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-25"></a>
<h2>25. Unité de calcul</h2>
<p><b>Unité de calcul</b> définit la manière dont SHINARI-2D choisit entre le GPU et le CPU. La valeur par défaut est <b>Auto</b>.</p>
<table>
  <tr><th>Choix</th><th>Comportement</th></tr>
  <tr><td><b>CPU uniquement</b></td><td>Effectue l’analyse uniquement sur le CPU.</td></tr>
  <tr><td><b>Auto</b></td><td>Utilise le GPU uniquement si les conditions d’analyse sont prises en charge, si la charge de calcul est suffisante et si <code>setup.bat</code> a enregistré que le GPU fonctionne sur cet ordinateur. Sinon, utilise le CPU. La charge est trop faible lorsque le produit du nombre de points de mesure par le nombre d’images est inférieur à 150\u00a0000.</td></tr>
  <tr><td><b>GPU requis</b></td><td>Si le GPU ne peut pas être utilisé ou ne dispose pas d’un résultat de vérification enregistré, l’analyse ne démarre pas et ne bascule jamais sur le CPU.</td></tr>
</table>

<h4>Conditions d’analyse sur GPU</h4>
<table>
  <tr><th>Élément</th><th>Pris en charge sur GPU</th></tr>
  <tr><td><b>Méthode d’analyse</b></td><td>ZNCC</td></tr>
  <tr><td>Mode de référence</td><td>Référence fixe, <b>Estimation initiale incrémentale</b></td></tr>
  <tr><td>Méthode sous-pixel</td><td><b>Ajustement parabolique</b>, <b>Ajustement gaussien</b>, <b>IC-GN</b></td></tr>
  <tr><td><b>Interpolation IC-GN</b></td><td><b>bspline5</b>, <b>bspline3</b></td></tr>
  <tr><td><b>Fonction de forme</b></td><td><b>Ordre 1</b>, <b>Ordre 2</b></td></tr>
  <tr><td>Type d’image</td><td>Entier sur 8 et 16\u00a0bits, virgule flottante sur 32 et 64\u00a0bits</td></tr>
</table>
<p>En mode laboratoire, la corrélation incrémentale, la prédiction du mouvement global et l’analyse progressive, y compris lorsqu’elle est associée à l’<b>Estimation initiale incrémentale</b>, sont également prises en charge sur GPU. La corrélation incrémentale ne s’exécute sur GPU que si la méthode sous-pixel est <b>IC-GN</b>. muDIC s’exécute sur CPU.</p>
<p>Après la vérification du GPU, les modes de référence et les méthodes sous-pixel pris en charge peuvent l’utiliser. Une combinaison ayant échoué à la vérification du GPU peut utiliser le CPU. L’analyse progressive peut être associée à l’<b>Estimation initiale incrémentale</b>. Dans cette combinaison, les résultats du GPU et du CPU peuvent différer légèrement. Là où l’appariement est instable, par exemple dans des motifs répétitifs, les résultats peuvent différer fortement\u00a0: le GPU et le CPU peuvent apparier un même point avec des motifs différents, ou la valeur de ce point peut manquer sur un seul des deux.</p>

<h4>Vérification au démarrage et échec</h4>
<p>Au début d’une analyse, la vérification du démarrage du GPU attend jusqu’à 2\u00a0minutes et vous pouvez l’arrêter pendant cette attente. Si le délai de vérification expire, l’analyse ne démarre pas et ne bascule pas sur le CPU, même en mode <b>Auto</b>. Réessayez plus tard ou sélectionnez explicitement <b>CPU uniquement</b> pour analyser sur le CPU.</p>
<p>Si le traitement sur GPU échoue pendant une analyse en mode <b>Auto</b>, tous les résultats partiels du GPU sont abandonnés et l’analyse redémarre sur le CPU à partir de la première image de la plage. <b>GPU requis</b> signale l’échec et termine l’analyse. Dans une analyse par lots en mode <b>Auto</b>, dès que le GPU est considéré comme défaillant, les tâches restantes s’exécutent sur le CPU.</p>
<p>Le traitement sur GPU peut échouer si la mémoire GPU est insuffisante, si la ROI contient une région sans texture (zone uniforme) ou si une autre analyse utilise le GPU. Choisissez <b>CPU uniquement</b> pour conserver toute la ROI et les mêmes paramètres d’analyse. Pour poursuivre sur GPU, augmentez le pas de grille ou réduisez la taille d’imagette si la mémoire est insuffisante, ou excluez de la ROI les zones uniformes si une région sans texture est à l’origine de l’échec.</p>
<p>Lorsque <b>Auto</b> utilise le CPU, survolez «\u00a0Unité de calcul\u00a0: CPU (voir la raison)\u00a0» dans la barre d’état pour en connaître la raison.</p>

<h4>Configuration du GPU</h4>
<p><code>setup.bat</code> installe les composants GPU et vérifie le GPU sur cet ordinateur. L’analyse sur GPU nécessite un GPU NVIDIA de génération Turing ou ultérieure (capacité de calcul 7,5 ou plus) et un pilote NVIDIA de version 580 ou ultérieure. Le programme vérifie que le GPU mesure des déplacements connus, fractions de pixel comprises, sur trois images (une image de référence et deux images décalées) analysées avec <b>Estimation initiale incrémentale</b> et IC-GN. Si la vérification a réussi sur cet ordinateur et que le résultat est encore valide, elle ne se répète pas. Si la dernière vérification du GPU signale un échec pour certaines méthodes, le programme répète la vérification, y compris pour ces méthodes. Le programme répète aussi la vérification lorsqu’une mise à jour de SHINARI-2D modifie le calcul sur GPU ou lorsque vous changez l’environnement d’exécution, par exemple le pilote GPU. L’analyse sur CPU fonctionne que la vérification réussisse ou non.</p>
<p>Pour ignorer la préparation et la vérification du GPU, ouvrez PowerShell dans le dossier SHINARI-2D contenant <code>setup.ps1</code> et exécutez la commande suivante à la place de <code>setup.bat</code>.</p>
<p><code>powershell -NoProfile -ExecutionPolicy Bypass -File .\\setup.ps1 -SkipGpuSetup</code></p>
<p>Si un message concernant le résultat enregistré de la vérification du GPU apparaît, fermez SHINARI-2D et exécutez de nouveau <code>setup.bat</code> pour refaire la vérification du GPU. Si elle réussit, l’analyse peut utiliser le GPU. Sur un ordinateur sans GPU NVIDIA, aucune action n’est nécessaire\u00a0; l’analyse s’exécute sur le CPU.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-26"></a>
<h2>26. Menu Paramètres</h2>
<p>Le menu <b>Paramètres</b> permet de modifier le mode d’analyse, la langue, le thème et la disposition.</p>
<table>
  <tr><th>Élément</th><th>Comportement</th></tr>
  <tr><td><b>Mode d’analyse</b></td><td>Le <b>Mode standard</b> affiche uniquement les commandes nécessaires à l’analyse ZNCC. Le <b>Mode laboratoire</b> ajoute les commandes des fonctions énumérées au §1.2. Le changement de mode n’efface pas les valeurs saisies.</td></tr>
  <tr><td><b>Langue / Language</b>, <b>Thème</b></td><td>Une modification prend effet après un redémarrage. SHINARI-2D vous demande si vous souhaitez redémarrer maintenant.</td></tr>
  <tr><td><b>Rétablir la disposition par défaut</b></td><td>Rétablit la largeur des onglets de gauche et du volet de droite, ainsi que la répartition en hauteur entre la vue et les commandes situées en dessous.</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-27"></a>
<h2>27. Clavier et souris</h2>
<h3>27.1 Clavier</h3>
<table>
  <tr><th>Touche</th><th>Action</th></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">O</span></td><td>Ouvrir une vidéo / TIFF</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">E</span></td><td>CSV par imagette</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">S</span></td><td>Enregistrer le projet</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">Maj</span>+<span class="key">S</span></td><td>Enregistrer le projet sous (.dicproj)…</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">Q</span></td><td>Quitter</td></tr>
  <tr><td><span class="key">F1</span> / <span class="key">Maj</span>+<span class="key">F1</span></td><td>Ouvrir le Manuel simplifié / Manuel détaillé</td></tr>
  <tr><td><span class="key">Espace</span> / <span class="key">Origine</span> / <span class="key">Fin</span></td><td>Espace lance la lecture ou la met en pause. Origine et Fin permettent d’accéder à la première et à la dernière image.</td></tr>
  <tr><td>← → ↑ ↓</td><td>Lorsqu’un point est épinglé, déplacer la dernière épingle ajoutée ou déplacée vers le point de mesure voisin. Si aucun point n’est épinglé, ← et → permettent d’accéder à l’image précédente ou suivante.</td></tr>
  <tr><td><span class="key">Échap</span></td><td>Retirer toutes les épingles. Lorsque le graphique de série temporelle est au premier plan, Échap rétablit la vue complète d’un graphique agrandi et ferme un graphique en vue complète.</td></tr>
</table>

<h3>27.2 Souris dans la vue et le graphique de série temporelle</h3>
<table>
  <tr><th>Opération</th><th>Action</th></tr>
  <tr><td>Tourner la molette dans la vue</td><td>Agrandir ou réduire la vue.</td></tr>
  <tr><td>Glisser avec le bouton gauche dans la vue</td><td>Déplacer la vue.</td></tr>
  <tr><td>Cliquer avec le bouton droit dans la vue</td><td>Épingler le point de mesure le plus proche du curseur avec un cercle rouge et afficher son graphique de série temporelle.</td></tr>
  <tr><td><span class="key">Ctrl</span>+clic droit dans la vue</td><td>Ajouter un autre point de mesure et superposer les séries temporelles dans des couleurs différentes.</td></tr>
  <tr><td>Cliquer avec le bouton gauche sur le graphique de série temporelle</td><td>Accéder à l’image correspondant à cette position.</td></tr>
  <tr><td><span class="key">Ctrl</span>+glisser ou tourner la molette sur le graphique de série temporelle</td><td>Ctrl+glisser agrandit une zone rectangulaire et la molette agrandit ou réduit la vue. Double-cliquez ou appuyez sur <span class="key">Échap</span> pour revenir à la vue complète. Lorsque 200\u00a0images ou moins sont visibles, un point apparaît pour chaque image.</td></tr>
  <tr><td>Cliquer sur <b>Filtre temporel</b> dans le graphique de série temporelle</td><td>Ouvre les paramètres du filtre temporel. §16</td></tr>
</table>
<p>Dans le graphique de série temporelle, une courbe d’essai porte la mention <b>Aperçu du filtre</b> et une courbe obtenue en appliquant le filtre à tous les résultats d’analyse porte la mention <b>Après filtrage</b>.</p>
<p>Les résultats corrigés sont préparés en arrière-plan après une analyse ou le chargement d’un projet. Jusqu’à ce qu’ils soient prêts, le graphique affiche <b>Données d’origine</b>\u00a0; si une vue corrigée est sélectionnée, elle est mise à jour à la fin de la préparation.</p>
<p>Pendant la conversion de la mesure de déformation, la déformation exprimée dans la mesure de déformation enregistrée reste visible. Jusqu’à la fin de la correction ou de la conversion d’une image, la dernière image terminée reste visible avec son numéro et ses valeurs.</p>

<h3>27.3 Onglets</h3>
<table>
  <tr><th>Opération</th><th>Action</th></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">T</span> / <b>+</b> en haut à droite</td><td>Ajouter un nouvel onglet de projet vide. Pour ouvrir une analyse enregistrée, utilisez <b>Ouvrir un projet</b> dans cet onglet.</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">W</span></td><td>Fermer l’onglet courant. La fermeture du dernier onglet ferme SHINARI-2D.</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-28"></a>
<h2>28. Fichier journal</h2>
<p>Le fichier journal vous aide à trouver et à signaler la cause d’une erreur. Son emplacement habituel est <code>%TEMP%\\shinari\\shinari.log</code>. Le chemin réel apparaît à l’extrémité droite de la barre d’état dans le premier onglet ouvert au démarrage.</p>
<p>Le journal enregistre notamment les erreurs d’analyse, les erreurs inattendues et les numéros des images qui n’ont pas pu être lues ou comparées pendant l’optimisation.</p>

<h4>Rédiger un rapport à l’aide du journal</h4>
<ol>
  <li>Ouvrez le journal dans un éditeur de texte tel que le Bloc-notes et copiez uniquement les lignes pertinentes autour de l’erreur dans <b>Description (obligatoire)</b> de l’onglet <b>Aide</b>. <b>Description (obligatoire)</b> peut contenir au maximum 8\u00a0000 caractères, y compris le reste de votre rapport.</li>
  <li>Retirez du texte copié les informations personnelles, les données non publiées et les emplacements de fichiers.</li>
  <li>Renseignez <b>E-mail de réponse (facultatif)</b> si vous souhaitez recevoir des demandes de précisions.</li>
</ol>
<p>Le formulaire accepte uniquement les pièces jointes au format image PNG/JPEG, pas les fichiers journaux. Le §22.1 explique le formulaire.</p>

<h4>Si un journal ne peut pas être créé</h4>
<p>Si un journal ne peut pas être créé, SHINARI-2D démarre tout de même et la barre d’état affiche «\u00a0Aucun fichier journal\u00a0». Dans ce cas, indiquez dans votre rapport le message d’erreur affiché, votre dernière opération et le lecteur sur lequel vous enregistriez.</p>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-29"></a>
<h2>29. Choix des paramètres d’analyse</h2>
<p>Choisissez la taille d’imagette, le pas de grille et la zone de recherche en fonction de vos images et de la déformation. Réglez-les dans l’ordre suivant, puis vérifiez les résultats.</p>
<ol>
  <li>Réglez <b>Fréquence d’images [fps]</b>, <b>Échelle mm/px</b> et la ROI en fonction de vos conditions d’acquisition.</li>
  <li>Choisissez la taille d’imagette et le pas de grille en fonction de la taille des taches du mouchetis et de la plus petite déformation que vous souhaitez observer. Le §6.2 fournit une indication.</li>
  <li>Vérifiez dans le tableau du §6.5 le déplacement à couvrir et réglez <b>Zone de recherche</b> sur une valeur supérieure à ce déplacement.</li>
  <li>Sur des images représentatives, vérifiez les valeurs de corrélation et la proportion de valeurs manquantes.</li>
  <li>Si vous ajoutez une correction, un filtre temporel ou un prétraitement des images, comparez le résultat à celui obtenu sans ce traitement et vérifiez que la déformation locale est conservée.</li>
</ol>
<p>Pour vérifier la précision du déplacement et de la déformation, analysez des images acquises dans les mêmes conditions avec un déplacement connu, puis comparez les résultats. Utilisez aussi les mêmes images pour vérifier l’effet d’une correction, d’un filtre temporel ou d’un prétraitement des images.</p>

<h4>Lorsque les résultats ne sont pas ceux attendus</h4>
<table>
  <tr><th>Symptôme</th><th>Cause</th><th>Action</th></tr>
  <tr><td>Les valeurs manquantes augmentent dans les images présentant un mouvement important</td><td>Le déplacement dépasse la zone de recherche et le pic de corrélation se trouve au bord de cette zone. La valeur d’un point de mesure dont le pic se trouve sur ce bord est marquée comme manquante.</td><td>Réglez <b>Zone de recherche</b> sur une valeur supérieure au déplacement maximal. Le déplacement à couvrir dépend du mode de référence\u00a0; consultez le tableau du §6.5.</td></tr>
  <tr><td>Certains points de mesure diffèrent fortement de leurs voisins</td><td>Lorsque le déplacement dépasse la zone de recherche, un autre motif à l’intérieur de la zone peut être apparié. Les valeurs de ces points ne sont pas marquées comme manquantes.</td><td>Revoyez <b>Zone de recherche</b>. Utilisez la correction du §15 pour remplacer les valeurs aberrantes restantes.</td></tr>
  <tr><td>Nombreuses valeurs manquantes ou champ de déplacement tacheté</td><td>L’imagette est trop petite pour contenir suffisamment de mouchetis pour l’appariement.</td><td>Augmentez la valeur d’<b>Imagette</b>.</td></tr>
  <tr><td>Une déformation fine semble aplatie</td><td>L’imagette est grande et moyenne la déformation.</td><td>Diminuez la valeur d’<b>Imagette</b>. Si l’appariement devient instable, essayez la taille initiale avec la fonction de forme du second ordre d’IC-GN et comparez les résultats comme indiqué au §7.</td></tr>
  <tr><td>Une déformation est mesurée alors que la surface ne se déforme pas dans le plan</td><td>Dans les images 2D à caméra unique, un mouvement hors plan produit un déplacement et une déformation apparents dans le plan.</td><td>Les paramètres d’analyse ne peuvent pas supprimer cet effet. Refaites l’acquisition de sorte que la surface ne se déplace pas en profondeur.</td></tr>
  <tr><td>Les valeurs dérivent au fil des images <b>[mode laboratoire uniquement]</b></td><td>Avec la corrélation incrémentale, les erreurs d’appariement s’accumulent au fil du temps.</td><td>Maintenez le déplacement entre deux images analysées consécutives dans la zone de recherche et vérifiez l’erreur cumulée avec un déplacement connu.</td></tr>
  <tr><td><b>Lissage du déplacement σ</b> atténue la déformation locale <b>[mode laboratoire uniquement]</b></td><td>σ est exprimé en unités de pas de grille. Le lissage atténue aussi la déformation locale.</td><td>Comparez les valeurs envisagées à σ = 0 et choisissez une valeur qui conserve les amplitudes connues et les plus petites structures dont vous avez besoin. Pour conserver le même écart type en pixels lorsque le pas de grille augmente, réduisez σ du même facteur. §6.8</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-30"></a>
<h2>30. Dépannage</h2>
<p>Si un message apparaît, recherchez la ligne contenant le même texte dans le tableau ci-dessous.</p>

<h4>Messages et problèmes de démarrage</h4>
<table>
  <tr><th>Symptôme</th><th>Cause</th><th>Action</th></tr>
  <tr><td>L’espace disponible à l’emplacement de destination est insuffisant ou le quota de stockage est atteint.</td><td>Le lecteur qui contient la destination manque d’espace libre ou le quota de la destination est atteint. Même en cas d’écrasement, il faut disposer d’espace pour l’ancien fichier et le nouveau fichier temporaire jusqu’à la fin de l’opération.</td><td>Supprimez d’autres fichiers devenus inutiles ou choisissez une autre destination.</td></tr>
  <tr><td>Impossible d’accéder au fichier ou au dossier indiqué.</td><td>Vos droits d’accès sont insuffisants ou une autre application a ouvert le fichier.</td><td>Fermez cette application et réessayez, ou choisissez un emplacement accessible en écriture.</td></tr>
  <tr><td>La destination est en lecture seule.</td><td>Il est impossible d’écrire dans la destination.</td><td>Choisissez une destination accessible en écriture.</td></tr>
  <tr><td>Mémoire insuffisante pour terminer l’opération.</td><td>La mémoire est insuffisante.</td><td>Fermez les autres applications ou divisez la plage d’images et analysez les parties séparément. Si vous la divisez, vérifiez aussi l’image de référence et les paramètres du filtre temporel.</td></tr>
  <tr><td>Impossible de terminer l’opération sur le fichier ou le périphérique.</td><td>Ce message ne permet pas à lui seul de déterminer une cause précise.</td><td>Vérifiez si une autre application utilise le fichier et si la destination est accessible. Si le problème persiste, transmettez le message et l’extrait pertinent du journal selon la méthode décrite au §28.</td></tr>
  <tr><td>Une opération échoue de manière inattendue</td><td>Le message ne permet pas de déterminer la cause.</td><td>Si la boîte de dialogue indique l’opération à effectuer, suivez-la. Sinon, transmettez le message et l’extrait pertinent du journal selon la méthode décrite au §28.</td></tr>
  <tr><td>Erreur «\u00a0La ROI est trop petite\u00a0»</td><td>La ROI ne peut contenir aucune imagette.</td><td>Réduisez la taille de l’imagette ou agrandissez la ROI.</td></tr>
  <tr><td>Le chemin d’un dossier ou d’un fichier est trop long</td><td>Le dossier extrait ou la destination se trouve à un niveau trop profond dans l’arborescence.</td><td>Utilisez un dossier extrait et une destination moins profonds. Ne renommez pas les fichiers dans <code>output/simple_optimizer/</code>.</td></tr>
  <tr><td>L’espace disque vient à manquer lors de la première installation alors que SHINARI-2D a été extrait sur un autre lecteur</td><td>Outre le dossier extrait, l’installation nécessite de l’espace libre pour l’environnement Python propre à SHINARI-2D dans <code>%LOCALAPPDATA%\\SHINARI-2D</code> et pour les fichiers temporaires dans <code>%TEMP%</code>.</td><td>Vérifiez l’espace libre sur les lecteurs qui contiennent ces deux emplacements. Ils se trouvent généralement tous deux sur le lecteur C:. Pour plus de détails, consultez la section «\u00a0Storage and updates\u00a0» du fichier <code>README.md</code> du dossier <code>SHINARI-2D</code>.</td></tr>
  <tr><td>Une erreur se produit avec muDIC <b>[mode laboratoire uniquement]</b></td><td>muDIC n’est pas installé, SHINARI-2D n’a pas été redémarré après l’installation ou un paramètre muDIC ne convient pas.</td><td>Installez muDIC comme indiqué au §8 et redémarrez SHINARI-2D. Si muDIC est installé, vérifiez les paramètres <b>Points de contrôle X</b>, <b>Points de contrôle Y</b>, <b>Degré de la B-spline</b> et <b>Itérations max.</b></td></tr>
</table>

<h4>Problèmes d’analyse et d’affichage</h4>
<table>
  <tr><th>Symptôme</th><th>Cause</th><th>Action</th></tr>
  <tr><td>Aucun déplacement n’est détecté</td><td>Le mouvement dépasse la zone de recherche ou le motif ne suffit pas à l’appariement.</td><td>Élargissez la zone de recherche. Vérifiez que le mouchetis est suffisant et augmentez le contraste de l’image si nécessaire.</td></tr>
  <tr><td>L’analyse est très lente</td><td>Le nombre de points de mesure et d’images est trop élevé.</td><td>Augmentez le pas de grille, réduisez la ROI ou augmentez la valeur du champ <b>Intervalle entre images</b> pour analyser moins d’images. §3</td></tr>
  <tr><td>Les résultats sont très bruités</td><td>Le mouchetis peut être peu contrasté ou l’imagette trop petite. En mode laboratoire, la corrélation incrémentale peut aussi accumuler les erreurs d’appariement au fil du temps.</td><td>Vérifiez le mouchetis et les valeurs de corrélation. Essayez séparément une imagette plus grande et la correction du §15. Si vous utilisiez la corrélation incrémentale, comparez aussi avec <b>Estimation initiale incrémentale</b>, qui conserve la même image de référence. Le lissage atténue aussi les structures locales\u00a0: utilisez la plus faible intensité qui convienne.</td></tr>
  <tr><td>Les très petites vibrations ne sont pas visibles</td><td>La moyenne temporelle ou un pas de grille élevé réduit l’amplitude.</td><td>Vérifiez d’abord les résultats bruts. Réduisez ensuite la fenêtre de <b>Moyenne glissante</b> du filtre temporel et le nombre d’<b>Images</b> de l’étape <b>Moyenne temporelle</b> du prétraitement des images, puis utilisez un pas de grille plus petit si nécessaire. En mode laboratoire, réduisez aussi la valeur du champ <b>Lissage du déplacement σ</b>.</td></tr>
  <tr><td>Les croix aux centres des imagettes sont trop petites ou trop grandes</td><td>La longueur des branches des croix dépend du pas de grille utilisé pendant l’analyse.</td><td>Placez le curseur sur la vue et tournez la molette pour agrandir ou réduire l’affichage. Ce réglage ne nécessite pas de relancer l’analyse. §20</td></tr>
  <tr><td>La cartographie dépasse la ROI</td><td>Aux positions suivies, la cartographie accompagne les points de mesure, qui peuvent sortir de la ROI initiale.</td><td>Sélectionnez <b>Interpolé (positions de référence)</b> pour vérifier la zone analysée. Si la zone est incorrecte, cochez <b>Activer la ROI</b>, définissez le rectangle voulu et relancez l’analyse.</td></tr>
  <tr><td>Le champ de déplacement contient des pointes qui diffèrent fortement des points voisins</td><td>Des appariements erronés ou des sauts produisent des valeurs aberrantes.</td><td>Activez <b>Appliquer la correction</b> dans <b>Post-traitement / correction</b>, puis réglez <b>Affichage</b> sur <b>Centre de l’imagette (après correction)</b>. Le §15 explique les étapes de correction.</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-31"></a>
<h2>31. Noms des méthodes d’analyse</h2>
<p>Un fichier <code>.json</code> de préréglage d’analyse enregistre la méthode d’analyse sous l’identifiant interne du tableau ci-dessous et non sous le libellé de l’interface.</p>
<table>
  <tr><th>Libellé de l’interface</th><th>Identifiant interne</th><th>Description</th></tr>
  <tr><td>ZNCC</td><td><code>TplMatch</code></td><td>Appariement des imagettes par corrélation croisée centrée normalisée. §6.1</td></tr>
  <tr><td>muDIC <b>[mode laboratoire uniquement]</b></td><td><code>muDIC</code></td><td>Corrélation d’images numériques (CIN) plein champ avec des B-splines. §8</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="method-references"></a>
<h3>31.1 Principales références</h3>
<p>Les publications suivantes décrivent les méthodes d’analyse et la bibliothèque d’analyse externe.</p>
<ul>
  <li>IC-GN\u00a0: <a href="https://doi.org/10.1023/B:VISI.0000011205.11775.fd">Baker and Matthews (2004). Lucas-Kanade 20 Years On: A Unifying Framework.</a></li>
  <li>CIN par IC-GN\u00a0: <a href="https://doi.org/10.1007/s11340-013-9717-6">Pan, Li and Tong (2013). Fast, Robust and Accurate Digital Image Correlation Calculation Without Redundant Computations.</a></li>
  <li>Fonction de forme d’ordre 2\u00a0: <a href="https://doi.org/10.1007/BF02326485">Lu and Cary (2000). Deformation Measurements by Digital Image Correlation: Implementation of a Second-order Displacement Gradient.</a></li>
  <li>IC-GN d’ordre 2\u00a0: <a href="https://doi.org/10.1016/j.optlaseng.2014.05.013">Gao, Cheng, Su, Xu, Zhang and Zhang (2015). High-efficiency and High-accuracy Digital Image Correlation for Three-dimensional Measurement.</a></li>
  <li>ZNCC / ZNSSD\u00a0: <a href="https://doi.org/10.1364/AO.49.005501">Pan, Xie and Wang (2010). Equivalence of digital image correlation criteria for pattern matching.</a></li>
  <li>muDIC\u00a0: <a href="https://doi.org/10.1016/j.softx.2019.100391">Olufsen, Andersen and Fagerholt (2020). μDIC: An open-source toolkit for digital image correlation.</a></li>
</ul>
<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-a"></a>
<h2 id="gui-labels">Annexe A\u00a0: libellés de l’interface</h2>
<p>Cette annexe donne la signification des libellés de l’interface, regroupés selon leur emplacement. Le dernier tableau rassemble les éléments ajoutés en mode laboratoire. La plupart des champs de saisie et des boutons affichent une info-bulle lorsque vous les survolez.</p>

<h4>Onglet Prétraitement</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td><b>Prétraiter les images</b></td><td>Lorsque l’option est activée, exécute les <b>Étapes de traitement</b> avant l’analyse. §23</td></tr>
  <tr><td><b>Étapes de traitement</b></td><td>Liste des étapes à exécuter avant l’analyse. §23</td></tr>
  <tr><td><b>Correction de champ plat (I/I0)</b></td><td>Divise chaque image par l’image de champ plat (I0). §23</td></tr>
  <tr><td><b>Enregistrer en entiers sur 16\u00a0bits</b></td><td>Dans <b>Correction de champ plat (I/I0)</b>, indique si les images traitées sont enregistrées en fichiers TIFF compressés à entiers sur 16\u00a0bits. §23</td></tr>
  <tr><td><b>Densité optique (DO)</b></td><td>Calcule la densité optique à partir de la différence des logarithmes de l’image de fond et de chaque image. §23</td></tr>
  <tr><td><b>Transformation logarithmique (Beer-Lambert)</b></td><td>Calcule le logarithme du rapport entre la valeur du pixel et une intensité de référence. §23</td></tr>
  <tr><td><b>Suppression des pixels aberrants</b></td><td>Remplace un pixel qui s’écarte de la médiane de son voisinage par cette médiane. §23</td></tr>
  <tr><td><b>Suppression temporelle des pixels aberrants</b></td><td>Remplace par la médiane locale les points présents dans une seule image. §23</td></tr>
  <tr><td><b>Moyenne temporelle</b></td><td>Calcule la moyenne de plusieurs images proches dans le temps. §23</td></tr>
  <tr><td><b>Pondération</b></td><td>Dans <b>Moyenne temporelle</b>, choisit <b>Poids uniformes</b> ou <b>Pondération gaussienne</b>. §23</td></tr>
  <tr><td><b>Flou gaussien</b></td><td>Applique un flou à chaque image. §23</td></tr>
  <tr><td><b>Soustraction du flou gaussien</b></td><td>Soustrait une image floutée avec un grand σ pour retirer les variations lentes d’intensité. §23</td></tr>
  <tr><td><b>Contraste local</b></td><td>Augmente le contraste local avec CLAHE. §23</td></tr>
  <tr><td><b>Encodage DO 16\u00a0bit fixe</b></td><td>Enregistre les valeurs traitées en entiers sur 16\u00a0bits dans des fichiers TIFF selon une formule fixe. §23</td></tr>
  <tr><td><b>Plage d’affichage</b></td><td>Mesure le minimum et le maximum d’une région et les utilise comme plage d’affichage. §23</td></tr>
  <tr><td><b>Charger un préréglage</b></td><td>Charge un préréglage de prétraitement depuis un fichier. §23</td></tr>
  <tr><td><b>Enregistrer</b></td><td>Enregistre le préréglage de prétraitement. §23</td></tr>
  <tr><td><b>Enregistrés ▾</b></td><td>Charge un préréglage de prétraitement depuis une liste. §23</td></tr>
  <tr><td><b>Ouvrir la fenêtre de prétraitement</b></td><td>Ouvre l’écran de prétraitement dans une fenêtre distincte. §23</td></tr>
  <tr><td><b>Export (base\u00a01)</b></td><td>Dans la fenêtre de prétraitement, définit la plage d’images à exporter, comptée à partir de 1. §23</td></tr>
  <tr><td><b>Fond basse fréquence retiré</b></td><td>Dans le volet <b>Image traitée</b> de la fenêtre de prétraitement, montre l’image soustraite par <b>Soustraction du flou gaussien</b>. §23</td></tr>
  <tr><td><b>Pixels remplacés</b></td><td>Dans le volet <b>Image traitée</b> de la fenêtre de prétraitement, montre les pixels remplacés par <b>Suppression temporelle des pixels aberrants</b>. §23</td></tr>
</table>

<h4>Onglet Entrée</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td><b>Ouvrir une vidéo / TIFF</b></td><td>Ouvre une vidéo ou un fichier TIFF multipage. §2</td></tr>
  <tr><td><b>Ouvrir un dossier d’images</b></td><td>Ouvre un dossier contenant une séquence d’images. §2</td></tr>
  <tr><td><b>Plage / échelle</b></td><td>Groupe qui définit la plage d’images à analyser et les valeurs utilisées pour la conversion en temps et en longueur. §3</td></tr>
  <tr><td><b>Début</b>, <b>Fin</b>, <b>Intervalle entre images</b></td><td>Plage d’images et intervalle entre les images analysées. §3</td></tr>
  <tr><td><b>Fréquence d’images [fps]</b></td><td>Fréquence d’images de l’enregistrement. §3</td></tr>
  <tr><td><b>Échelle mm/px</b></td><td>Longueur correspondant à 1\u00a0px. §3</td></tr>
  <tr><td><b>Image de référence</b></td><td>Groupe qui construit l’image de référence. §4</td></tr>
  <tr><td><b>Source</b></td><td>Choisit les éléments à partir desquels l’image de référence est construite. §4</td></tr>
  <tr><td><b>Région d’intérêt (ROI)</b></td><td>Groupe qui définit la ROI. §5</td></tr>
  <tr><td><b>X</b>, <b>Y</b>, <b>Largeur</b>, <b>Hauteur</b></td><td>Position du coin supérieur gauche et taille de la ROI, en px. §5</td></tr>
  <tr><td><b>Tracer un rectangle</b>, <b>Image entière</b></td><td><b>Tracer un rectangle</b> définit la ROI par glissement sur la vue et <b>Image entière</b> l’étend à toute l’image. §5</td></tr>
</table>

<h4>Onglet Analyse</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td><b>Méthode d’analyse</b></td><td>Choisit la méthode d’appariement. ZNCC est le seul choix en mode standard. §6.1</td></tr>
  <tr><td><b>Unité de calcul</b></td><td>Définit la manière dont SHINARI-2D choisit l’unité de calcul pour l’analyse. §25</td></tr>
  <tr><td><b>Imagette</b></td><td>Longueur du côté de la région carrée utilisée pour l’appariement, en px. §6.2</td></tr>
  <tr><td><b>Pas de grille</b></td><td>Distance entre les centres d’imagettes voisins, en px. §6.4</td></tr>
  <tr><td><b>Zone de recherche</b></td><td>Rayon de recherche selon x et y à partir du centre de recherche, en px. §6.5</td></tr>
  <tr><td><b>Fenêtre de déformation N&times;N</b></td><td>Nombre de points de grille le long d’un côté de la fenêtre de déformation. §6.9</td></tr>
  <tr><td><b>1 (diff.)</b></td><td>Valeur par défaut de <b>Fenêtre de déformation N&times;N</b>. La déformation est calculée par différences centrées. §6.9</td></tr>
  <tr><td><b>Mesure de déformation</b></td><td>Choisit la manière de calculer la déformation à partir du gradient de déplacement. §13.2</td></tr>
  <tr><td><b>Régulariser le déplacement</b>, <b>Longueur d’onde à 90\u00a0% [px]</b></td><td>Lisse le champ de déplacement avant la dérivation. Sur une grille régulière, saisissez la longueur d’onde à laquelle un déplacement sinusoïdal suivant un axe de la grille conserve 90\u00a0% de son amplitude. §9.4</td></tr>
  <tr><td>Taille VSG</td><td>Estimation de la largeur de la zone de l’image utilisée pour calculer une valeur de déformation. §6.8</td></tr>
  <tr><td><b>Méthode</b></td><td>Choisit la méthode sous-pixel dans le groupe <b>Affinement sous-pixel</b>. §7</td></tr>
  <tr><td><b>Interpolation IC-GN</b></td><td>Choisit la manière dont <b>IC-GN</b> interpole l’image déformée. §7</td></tr>
  <tr><td><b>Fonction de forme</b></td><td>Choisit l’ordre de l’expression par laquelle <b>IC-GN</b> décrit la déformation dans l’imagette\u00a0: <b>Ordre 1</b> ou <b>Ordre 2</b>. §7</td></tr>
  <tr><td><b>Post-traitement / correction</b></td><td>Groupe qui détecte et remplace les valeurs aberrantes dans le champ de déplacement. §15</td></tr>
  <tr><td><b>Seuil des valeurs aberrantes</b></td><td>Seuil du résidu normalisé, calculé à partir de l’écart à la médiane du voisinage. §15</td></tr>
  <tr><td><b>Degré du polynôme</b></td><td>Degré de l’ajustement polynomial local. §15</td></tr>
  <tr><td><b>Rayon du voisinage</b></td><td>Rayon de la fenêtre d’ajustement polynomial local, en pas de grille. §15</td></tr>
  <tr><td><b>Appliquer à</b></td><td>Choisit si l’ajustement polynomial local s’applique uniquement aux valeurs aberrantes ou à tous les points. §15</td></tr>
  <tr><td><b>Filtre temporel</b></td><td>Groupe qui applique des filtres à la série temporelle de chaque point de mesure. §16</td></tr>
</table>

<h4>Onglet Optimisation</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td><b>Imagette</b></td><td>Tailles minimale et maximale des imagettes à comparer, en px. §9.1</td></tr>
  <tr><td><b>Lancer l’optimisation</b></td><td>Lance la comparaison des tailles d’imagette. §9</td></tr>
  <tr><td><b>Afficher la comparaison</b></td><td>Rouvre l’écran des résultats. §21</td></tr>
</table>

<h4>Onglet Exécution</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td><b>CSV par imagette</b></td><td>Écrit dans un seul fichier CSV les valeurs de toutes les imagettes pour toutes les images. §11.4</td></tr>
  <tr><td><b>Exporter la vidéo</b></td><td>Enregistre le volet droit dans une vidéo AVI. §11.2</td></tr>
  <tr><td><b>Exporter l’image</b></td><td>Enregistre le contenu actuel du volet droit au format PNG. §11.3</td></tr>
  <tr><td><b>Enregistrer un préréglage</b>, <b>Charger un préréglage</b></td><td>Enregistre et charge un préréglage d’analyse. §12</td></tr>
  <tr><td><b>Enregistrer sous</b></td><td>Enregistre le projet à l’emplacement de votre choix. §12.1</td></tr>
  <tr><td><b>Enregistrer</b></td><td>Enregistre le projet à son emplacement actuel. §12.1</td></tr>
  <tr><td><b>Ouvrir un projet</b></td><td>Charge un fichier <code>.dicproj</code> et restaure ses paramètres et ses résultats. §12.1</td></tr>
</table>

<h4>Volet droit</h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td><b>Vitesse</b></td><td>Multiplicateur de la vitesse de lecture et d’exportation vidéo. §11.2</td></tr>
  <tr><td><b>Affichage</b></td><td>Choisit le mode d’affichage. §13</td></tr>
  <tr><td><b>Champ</b></td><td>Choisit la grandeur représentée par les couleurs de la cartographie. §13.1</td></tr>
  <tr><td>Exx, Eyy, Exy</td><td>Déformation normale selon x, déformation normale selon y et déformation de cisaillement. §13.1</td></tr>
  <tr><td>&epsilon;1, &epsilon;2, &theta;_p</td><td>Déformation principale maximale, déformation principale minimale et angle de l’axe principal de la déformation principale maximale. §13.1</td></tr>
  <tr><td><b>Corrélation</b></td><td>Valeur de corrélation de l’appariement. §14</td></tr>
  <tr><td>U, V</td><td>Déplacements selon x et y, en px. §13.1</td></tr>
  <tr><td><b>Style de rendu</b></td><td>Choisit la manière de tracer la cartographie. Les valeurs ne changent pas. §19.1</td></tr>
  <tr><td><b>Barre de couleurs</b>, <b>Min</b>, <b>Max</b></td><td>Plage de la barre de couleurs. §19</td></tr>
  <tr><td><b>Opacité</b></td><td>Opacité de la cartographie tracée sur l’image.</td></tr>
  <tr><td><b>Seuil de corrélation</b></td><td>Seuil utilisé pour la coloration et le récapitulatif de corrélation. §14</td></tr>
  <tr><td><b>Options d’affichage</b></td><td>Ouvre une fenêtre permettant de régler la palette de couleurs, l’affichage des vecteurs et d’autres éléments similaires. §20</td></tr>
</table>

<h4>Éléments supplémentaires <b>[mode laboratoire uniquement]</b></h4>
<table>
  <tr><th>Libellé de l’interface</th><th>Signification</th></tr>
  <tr><td>muDIC</td><td>CIN plein champ avec interpolation par B-splines, choisie dans <b>Méthode d’analyse</b>. §8</td></tr>
  <tr><td><b>Analyse progressive (mode laboratoire)</b></td><td>Groupe qui recherche à nouveau le déplacement avec des imagettes de plus en plus petites. §6.3</td></tr>
  <tr><td><b>Corrélation incrémentale</b></td><td>Met à jour l’image de référence à chaque image déformée et additionne le déplacement de chaque image. §6.6</td></tr>
  <tr><td><b>Prédiction du mouvement global</b></td><td>Prédit le centre de recherche de chaque point de mesure à partir du mouvement de l’image entière. §6.6</td></tr>
  <tr><td><b>Estimation initiale incrémentale</b></td><td>Conserve l’image de référence et démarre chaque point de mesure à partir de sa solution dans l’image déformée précédente. Le mode standard l’utilise toujours. §6.7</td></tr>
  <tr><td><b>Lissage du déplacement &sigma;</b></td><td>Écart type du filtre gaussien appliqué au champ de déplacement avant la dérivation, en pas de grille. §6.8</td></tr>
  <tr><td><b>Suppression des artefacts statiques</b></td><td>Supprime des images, avant l’analyse, les salissures et les variations de luminosité fixes par rapport à la caméra. §6.10</td></tr>
  <tr><td><b>Source de la déformation</b></td><td>Choisit la source du calcul de la déformation\u00a0: <b>Champ de déplacement</b> ou <b>Fonction de forme de l’imagette</b>. §7</td></tr>
  <tr><td><b>Estimation temporelle (mode laboratoire)</b></td><td>Groupe qui estime à nouveau le déplacement brut à partir des valeurs aux instants voisins, en utilisant les valeurs de corrélation comme poids. §17</td></tr>
  <tr><td><b>Incompressibilité</b></td><td>Groupe qui calcule la déformation hors plan à partir d’un modèle d’incompressibilité. §18</td></tr>
  <tr><td><b>&epsilon;_zz (linéaire)</b>, <b>&epsilon;_zz (finie)</b></td><td>Déformation hors plan ajoutée à <b>Champ</b> en <b>Mode d’incompressibilité</b>. §18</td></tr>
  <tr><td><b>&gamma;_eq</b></td><td>Déformation de cisaillement équivalente ajoutée à <b>Champ</b> lorsque l’option <b>Approximation linéaire</b> est choisie en <b>Mode d’incompressibilité</b>. §18.4</td></tr>
  <tr><td><b>Comparaison des traitements sous-pixel et spatiaux</b></td><td>Groupe qui compare les méthodes sous-pixel et les effets du traitement spatial sur des images de vérité terrain. §9.5</td></tr>
</table>

<p><a href="#toc">↑ Retour au sommaire</a></p>

<a name="sec-b"></a>
<h2>Annexe B\u00a0: glossaire</h2>
<p>Ce glossaire définit les termes utilisés dans ce manuel et dans l’interface. La section indiquée à la fin de chaque entrée fournit les détails.</p>
<table>
  <tr><th>Terme</th><th>Signification</th></tr>
  <tr><td>CIN (corrélation d’images numériques)</td><td>Méthode de mesure qui apparie les motifs d’images prises avant et après une déformation afin d’obtenir le déplacement et la déformation.</td></tr>
  <tr><td>Image de référence</td><td>Image qui définit le déplacement nul et qui est, par défaut, la première image de la plage d’images. §4</td></tr>
  <tr><td>Image déformée</td><td>Image appariée à l’image de référence. §4</td></tr>
  <tr><td>Imagette</td><td>Région carrée de l’image utilisée pour l’appariement de chaque point de mesure. §6.2</td></tr>
  <tr><td>Point de mesure</td><td>Point de la grille où le déplacement est déterminé, situé au centre d’une imagette. §6.4</td></tr>
  <tr><td>Pas de grille</td><td>Distance entre les centres d’imagettes voisins, définie dans <b>Pas de grille</b>. §6.4</td></tr>
  <tr><td>Zone de recherche</td><td>Rayon de recherche selon x et y à partir du centre de recherche. §6.5</td></tr>
  <tr><td>ROI (région d’intérêt)</td><td>Zone rectangulaire à analyser. §5</td></tr>
  <tr><td>ZNCC (corrélation croisée centrée normalisée)</td><td>Corrélation croisée insensible aux différences d’intensité moyenne et de contraste. §6.1</td></tr>
  <tr><td>ZNSSD (somme des écarts quadratiques centrée normalisée)</td><td>Somme des écarts quadratiques insensible aux différences d’intensité moyenne et de contraste, et grandeur minimisée par IC-GN. §7</td></tr>
  <tr><td>IC-GN (algorithme de Gauss-Newton par composition inverse)</td><td>Méthode qui apparie directement les images en déformant l’imagette et détermine par itération sa translation, son étirement, son cisaillement et sa rotation. §7</td></tr>
  <tr><td>Fonction de forme</td><td>Expression par laquelle IC-GN décrit la déformation dans l’imagette. L’ordre 1 ou l’ordre 2 peut être choisi. §7</td></tr>
  <tr><td>Coefficient de corrélation</td><td>Valeur comprise entre −1 et 1 qui exprime la concordance des motifs appariés\u00a0: plus elle est proche de 1, plus la concordance est forte. §14</td></tr>
  <tr><td>SNR (rapport signal sur bruit)</td><td>Rapport entre l’amplitude du signal et celle du bruit. §4</td></tr>
  <tr><td>Mouchetis</td><td>Motif aléatoire de taches à la surface de l’éprouvette, utilisé par la CIN comme repère pour l’appariement.</td></tr>
  <tr><td>Affinement sous-pixel</td><td>Procédé qui localise le pic de corrélation, trouvé au pixel entier le plus proche, avec une précision inférieure au pixel. §7</td></tr>
  <tr><td>Peak-locking</td><td>Erreur systématique qui décale les déplacements estimés vers des valeurs entières en pixels et apparaît sous forme de bandes périodiques dans le champ de déformation. §7</td></tr>
  <tr><td>Valeur manquante</td><td>Valeur NaN à un point de mesure. §6.5</td></tr>
  <tr><td>NaN (valeur non numérique)</td><td>Valeur qui indique qu’une grandeur est indéfinie et qui signale une valeur manquante dans les résultats d’analyse. §2.2</td></tr>
  <tr><td>Rejet</td><td>Étape au cours de laquelle IC-GN écarte un appariement et laisse une valeur manquante en ce point. §7</td></tr>
  <tr><td>Valeur aberrante</td><td>Point dont le déplacement, d’après le contrôle <b>Post-traitement / correction</b>, s’écarte de ceux des points de mesure voisins. §15</td></tr>
  <tr><td>Contrôle par la médiane du voisinage</td><td>Variante du test de la médiane normalisée qui détecte les valeurs aberrantes à partir de la différence entre chaque déplacement et la médiane de la fenêtre 3×3 qui contient le point. §15.1</td></tr>
  <tr><td>MAD (écart absolu médian)</td><td>Mesure de dispersion donnée par la médiane des écarts absolus par rapport à la médiane. §15.1</td></tr>
  <tr><td>Référence fixe</td><td>Mode par défaut dans lequel chaque image déformée est appariée à la même image de référence. §6</td></tr>
  <tr><td>Corrélation incrémentale <b>[mode laboratoire uniquement]</b></td><td>Mode qui met à jour l’image de référence à chaque image déformée et additionne le déplacement de chaque image. §6.6</td></tr>
  <tr><td>Estimation initiale incrémentale</td><td>Mode qui garde l’image de référence fixe et commence l’appariement à la position suivie sur l’image précédente. IC-GN reprend aussi les gradients de déplacement et les éventuels termes du second ordre. §6.7</td></tr>
  <tr><td>Référence personnalisée</td><td>Fonction qui construit une image de référence séparément des images analysées. §4</td></tr>
  <tr><td>Mesure de déformation</td><td>Type de déformation calculé à partir du gradient de déplacement\u00a0: déformation linéarisée, déformation de Green-Lagrange ou déformation logarithmique. §13.2</td></tr>
  <tr><td>Taille VSG</td><td>Estimation de la largeur de la zone de l’image utilisée pour calculer une valeur de déformation. §6.8</td></tr>
  <tr><td>VSG (jauge de déformation virtuelle)</td><td>Région de l’image qui influence une valeur de déformation et dont la largeur estimée est la taille VSG. §6.8</td></tr>
  <tr><td>Résolution spatiale nominale</td><td>Finesse déterminée par des paramètres tels que la taille de l’imagette. §6.2</td></tr>
  <tr><td>Résolution spatiale effective</td><td>Finesse à laquelle une déformation connue est effectivement retrouvée. §6.8</td></tr>
  <tr><td>RMSE (racine de l’erreur quadratique moyenne)</td><td>Racine carrée de la moyenne des erreurs au carré. §9.3</td></tr>
  <tr><td>Image de champ plat (I0)</td><td>Image prise sans l’éprouvette, utilisée par <b>Correction de champ plat (I/I0)</b> pour diviser les images acquises. §23</td></tr>
  <tr><td>CLAHE (égalisation adaptative d’histogramme à contraste limité)</td><td>Procédé utilisé par <b>Contraste local</b>, qui divise l’image en tuiles et égalise la distribution de luminosité de chaque tuile tout en limitant l’amplification du contraste. §23</td></tr>
  <tr><td>Mode standard</td><td>Mode d’analyse qui utilise ZNCC et n’affiche pas les commandes des fonctions du mode laboratoire. §1.2</td></tr>
  <tr><td>Mode laboratoire</td><td>Mode d’analyse qui affiche les fonctions du mode laboratoire en plus de celles du mode standard. §1.2</td></tr>
</table>
<p><a href="#toc">↑ Retour au sommaire</a></p>
"""
