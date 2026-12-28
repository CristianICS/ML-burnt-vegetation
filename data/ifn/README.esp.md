Los inventarios se descargan de la [página web del ministerio](https://www.miteco.gob.es/es/biodiversidad/temas/inventarios-nacionales/inventario-forestal-nacional.html).

Al trabajar conjuntamente con los tres inventarios, deben de homogenizarse previamente sus datos, ya que existen diferencias a la hora de nombrar las columnas (especialmente entre el IFN2 y los IFN3 y 4) y en sus tipos de datos.

En este documento se detallan las características más importantes de cada inventario y cuál es el proceso para su homogenización.

## Coordenadas

Las coordenadas del punto central de los estadillos que conforman los inventarios se descargan de la web institucional con **coordenadas imprecisas**. Incluyen un error para proteger su localización. Se han suministrado las coordenadas oficiales por el organismo responsable para el IFN4, en la carpeta [coordinates](./coordinates/).

## Estructura

Los inventarios se estructuran en varias bases de datos por inventario, con formatos que varían en función del inventario. Cada una de ellas contiene información con distinto nivel de agregación, desde un árbol hasta las estadísticas por provincias.

Para más información, ver los README de cada una de las carpetas en las que se han guardado.

## Datos requeridos

De entre todos los datos incluidos en los inventarios, se extraen solamente aquellos que permiten caracterizar la vegetación dominante de cada localización, así como su contenido de matorral.

Estos campos de interés no siempre se llaman igual ni aparecen en las mismas tablas.

| IFN2 | Correspondencia IFN3-4 | Tabla IFN2 | Tabla IFN3-4 | Descripción |
| ---- | ---------------------- | ----- | ----------- |
| ESTADILLO | Estadillo | DATEST | PCParcelas | ID único de la parcela. |
| PROVINCIA | Provincia | DATEST | PCParcelas | ID de la provincia a la que pertenece la parcela. |
| ANO | Ano | DATEST | PCParcelas | Año en el que se recopiló la información en campo. |
| ESPECIE1 | Especie / PosEsp == 1 | DATEST | PCEspParc | Código de la especie principal. |
| ESPECIE2 | Especie / PosEsp == 2 | DATEST | PCEspParc | Código de la especie secundaria. |
| OCUPA12 | Ocupa / PosEsp == 1 | DATEST | PCEspParc | Ocupación en porcentaje de la especie principal. |
| FRACCION2 | FccArb | DATEST | PCParcelas | Fracción de cabida cubierta (FCC) del conjunto de formaciones arbóreas. |
| FRACCAB | Fcc | MATORR | PCMatorral | FCC del matorral. |
| ALTUMED | Hm | MATORR | PCMatorral | Altura media del matorral en decímetros. |
| ESPECIE / HTOTAL | Especie / Ht | IIFL00BD | PCMayores | Altura en metros de cada árbol inventariado. |

Las uniones entre varias tablas se realizan utilizando las columnas con el ID de la parcela y el ID de la provincia.

### Fecha

El momento en el que tiene lugar el levantamiento de la parcela se registra en el IFN2 mediante el año de captura. Las columnas `FECHAGR` y `FECHAVE` hacen referencia a la fecha de digitalización y de verificación de los datos respectivamente, pero no a la toma de datos en campo. En los inventarios IFN3 e IFN4, también se recoge el mes y el día. Existen dos columnas, `FechaIni` y `FechaFin`, que recogen el momento de inicio y finalización de la toma de datos en la parcela (DD/MM/YYYY). Sin embargo, se selecciona la columna `Ano`, con la misma información que el IFN2.

### Fracción de cabida cubierta (FCC)

Es el porcentaje que representa la superficie de todas las copas de los árboles proyectada ortogonalmente sobre el área de la parcela.

Se estima a criterio de la persona encargada, marcando el porcentaje. En el IFN2, cuando toda la superficie esté cubierta por las copas se pondrá 99 (p 101 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)). Dentro del IFN3-4, este dato se divide entre la fracción total (integrando especies de matorral) y la fracción arbórea.

### Ocupación

Mide el grado de presencia de las especies de la parcela. Es un valor en porcentaje que indica el porcentaje de cobertura, estimada por la persona encargada.

La ocupación en el IFN2 se expresa en tantos por ciento con la cifra de las decenas. siendo 1 un 10% y 9 un 90%. El 0 corresponde con el 100% de ocupación. Si hay una sola especie la ocupación será el ciento por ciento (p 101 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)).

### Provincias

Los tres inventarios guardan las provincias según su código. Solamente se trabaja con las provincias de Aragón:

- Huesca: 22
- Teruel: 44
- Zaragoza: 50

### Especies

El IFN2 cuenta con alrededor de 100 especies forestales (p. 122 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)), y los IFN3 y 4 con 185 (Anexo 12 [del manual de campo](./ifn3/bdcampo_leeme.pdf). La clave `spp` se refiere a una especie sin determinar o a varias especies del mismo género.

También se inventariaron especies de matorral. El IFN2 contenía 29 especies (p. 127 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)), mientras que en los IFN3 y 4 el número aumenta hasta las 220.

Las siguientes especies del IFN2 pasaron a formar parte de las especies de matorral en los inventarios 3 y 4:

- 91 Boj
- 109 Crataegus spp.
- 110 Myrtus comunis
- 120 Cornus sanguinea
- 121 Euonymus europaeus

### Altura

En el IFN2, la tabla `IIFL00BD` contiene la altura de cada árbol en metros (`HTOTAL`). En los inventarios 3 y 4, dicha información se encuentra en la columna `Ht` de la tabla `PCMayores`.

También existe información de la altura del matorral, medida en decímetros en los tres inventarios.

## Homogenización

En primer lugar, es necesario definir cómo se relacionan las parcelas revisitadas durante los tres inventarios. Los inventarios 3 y 4 incluyen nuevas parcelas, que no están en el IFN2, pero también parcelas revisitadas (la mayoría). Esta últimas pueden haberse inventariado en la misma posición del IFN2, pero también existe la posibilidad de que se no se haya encontrado la posición o el centro de parcela del IFN2 y se haya vuelto a replantear. En los dos casos el número de estadillo coincide, aunque la localización sea distinta.

Las coordenadas oficiales se han obtenido solamente para los estadillos del IFN4, por lo que debe de asegurarse que los estadillos del IFN2 e IFN3 coincidan con esa localización.

Las parcelas que cambiaron de lugar tienen dos registros en el IFN3: `3C` (localización del IFN2) y `3E` (nueva localización). Se utiliza `3E`, ya que es la que se volvió a visitar en el IFN4: en las 94 parcelas en las que ambos registros tienen una especie principal distinta, el IFN4 coincide con `3E` en 77 y con `3C` en 8.

Por lo tanto, se seleccionan los siguientes estadillos:

- Todos los del IFN2 que estén recogidos en la tabla con las coordenadas reales;
- parcelas levantadas por primera vez en el IFN3 y 4 (`Cla` de tipo `N`);
- parcelas levantadas en el IFN-2/3 que han vuelto a apearse (`Cla` de tipo `A`) y una subclase:
    - 1 bien localizada
    - 3E levantada en el nuevo emplazamiento del IFN3 (solo en el IFN3)
    - 4, 4C y 6C replanteadas en el IFN3 por no localizarse el rejón del IFN2, solamente si el IFN4 las encontró después (`A1` en el IFN4)

Esta selección no garantiza por sí sola que todas las parcelas del IFN2 e IFN3 estén en las coordenadas oficiales: se conservan también las que el IFN4 no volvió a localizar, y las del IFN2 que cambiaron de lugar en el IFN3.

También se descartan las parcelas con un año fuera del periodo de cada inventario (1990-1995 en el IFN2, 1997-2007 en el IFN3 y 2008-2024 en el IFN4) y las que no tienen coordenadas oficiales. Las parcelas sin especies arbóreas se conservan, con los campos de especie vacíos.

La homogenización se ejecuta con el siguiente comando, indicando los inventarios a extraer:

```bash
python data/ifn/python/extract_ifn.py 2 3 4
```

Cada resultado se guarda en `ifn<número>/cleaned_ifn<número>.csv`. Estos archivos **contienen las coordenadas oficiales, por lo que no se han hecho públicos**. El nombre, el tipo y la conversión de cada columna se definen en [schema.py](./python/ifn/schema.py).

| Columna homogenizada | Columna original (IFN2 / IFN3-4) | Conversión | Descripción |
| -------------------- | -------------------------------- | ---------- | ----------- |
| `ifn` | | | Número del inventario. |
| `provincia` | PROVINCIA / Provincia | Texto a entero | Código de la provincia. En los IFN3-4 se toma del nombre del archivo. |
| `estadillo` | ESTADILLO / Estadillo | Texto a entero | ID de la parcela. |
| `year` | ANO / Ano | IFN2: + 1900 | Año del levantamiento. |
| `fcc_pct` | FRACCION2 / FccArb | Texto a entero | FCC arbórea (%). |
| `sp1`, `sp2` | ESPECIE1, ESPECIE2 / Especie | Texto a entero | Especies principal y secundaria, con los códigos propios de cada inventario. |
| `sp1_cover_pct` | OCUPA12 / Ocupa | x 10 (IFN2: 0 = 100 %) | Ocupación de la especie principal (%). |
| `sp1_mean_ht_cm` | HTOTAL / Ht | Metros a cm | Altura media de los árboles de la especie principal. |
| `shrub_mean_ht_cm` | ALTUMED / Hm | Decímetros a cm | Media de las alturas de las especies de matorral. |
| `shrub_fcc_sum_pct` | FRACCAB / Fcc | Suma | Suma de la FCC de las especies de matorral. Puede superar el 100 %. |
| `X_ETRS89_H30`, `Y_ETRS89_H30` | | | Coordenadas oficiales (EPSG:25830). |

## Otros datos

En los inventarios existe una gran cantidad de información, y que puede utilizarse más adelante para completar el estudio y caracterización de las parcelas utilizadas en el entrenamiento. No se han seleccionado como criterio de selección principal por existir diferencias entre los inventarios que hacen difícil homogenización.

### Tipo de masa

El IFN2 contiene la columna `MASAB1`, indica el tipo de masa de la `ESPECIB1` (p. 102 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)):

- 1 Artificial
- 2 Natural regular
- 3 Natural irregular
- 4 Dudoso

En los inventarios 3 y 4 esta información se encuentra en la columna `OrgMasa1` de la tabla `PCEspParc` con algunas modificaciones:

- 1 Natural
- 2 Artificial
- 3 Naturalizado

### Origen

En el IFN2, la columna `ORIGEB1` indica el origen de la especie dentro de la parcela (p. 102 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)).

- 1 Siembra o semilla
- 2 Plantación
- 3 Brote de cepa o raíz
- 4 Desconocido
- 5 Dudoso
- 6 Mixto

En los inventarios 3 y 4 esta información se encuentra en la columna `OrgMasa2` de la tabla `PCEspParc`. Los códigos 1-3 son idénticos, pero el resto se modifican por los siguientes:

- 4 Mixto semilla y brote de cepa
- 5 Mixto semilla y plantación
- 6 Mixto plantación y brote de cepa (eucaliptos)

Dentro de la tabla `PCEspParc` existe información complementaria al origen desde la perspectiva de la ordenación de montes, en la columna `TratMasa`:

- 1 Monte alto. Cuando todos los pies proceden de semilla.
- 2 Monte medio. Cuando coexisten pies de la misma especie, unos procedentes de semilla (brinzales) y otros de brote (chirpiales).
- 3 Monte bajo. Cuando todos los pies proceden de brote de cepa o de raíz.

### Pies mayores

Tabla `PIESMA` en IFN2, contiene la altura y dos diámetros (en función de la orientación de la medida) de los pies mayores inventariados en la parcela. Esta información es la misma que la contenida en la tabla `IIFL00BD`. Esta última contiene además parámetros relacionados con áreas y volúmenes:

- AREAB: Área basal en metros cuadrados.
- DN1 y DN2: Diámetros medidos en milímetros.

En los inventarios 3 y 4, dicha información se encuentra en la base de datos `Sig`, dentro de la tabla `Mayores_exs`: `G`, `Dn1` y `Dn2` respectivamente.

### Usos de suelo

En la tabla `DATES` del IFN2, la columna `USO2` contiene los siguientes usos: 

- 1 Bosque, monte arbolado, superficie forestal arbolada. FCC de especies forestales superior a cinco por ciento
- 3 Matorral, monte desarbolado, superficie forestal desarbolada.
- 4 Pastizal natural o con débil intervención humana.
- 5 Cultivos y prados con fuerte intervención humana.
- 6 Improductivo artificial.
- 7 Improductivo por aguas.
- 8 Improductivo natural.
- 9 Otros usos.

En los criterios del IFN2 (p. 101 del [manual](./ifn2/explicaciones_metodos_ocr.pdf), se especifica que "la separación entre el uso forestal arbolado (bosque) y el forestal desarbolado (matorral, pastizal) no es clara muchas veces. Nuestro criterio es que el bosque llega como mínimo hasta donde las copas cubren el terreno, y que los claros, bordes de los montes, pistas, cortafuegos, líneas eléctricas, etcétera, no rompen la continuidad del bosque y pueden entrar dentro del uso forestal arbolado". 

En la tabla `PCParcelas` de los IFN 3 y 4 existe la columna `Nivel1`:

- 1 Monte, superficie en la que vegetan especies arbóreas, arbustivas, de matorral o herbáceas (excepto cultivos agrícolas).
- 2 Agrícola, vegetación que se laborea con una fuerte intervención humana.
- 3 Artificial
- 4 Humedal
- 5 Agua

La columna `Nivel2` amplia la información anterior añadiendo el nivel morfoestructural de las parcelas de monte (`Nivel1` de tipo 1):

- 1 Monte arbolado. Especies forestales arbóreas (estructura vertical dominante) con una FCC igual o superior al 20%.
- 2 Monte arbolado ralo. Terreno de uso forestal poblado con especies arbóreas forestales como manifestación botánica dominante y con una FCC entre el [10 y el 20)%. También incluye terreno con especies de matorral o pastizal natural como manifestación vegetal dominante pero incluyendo árboles forestales con una FCC entre [10 y 20)%.
- 3 Monte temporalmente desarbolado. Terreno que en el pasado cercano era monte arbolado y actualmente está desprovisto de árboles, pero casi con seguridad en el futuro próximo volverá a estar cubierto de ellos.
- 4 Monte desarbolado. Terreno poblado con especies de matorral o/y pastizal natural o con débil intervención humana como manifestación vegetal dominante (con presencia o no de árboles forestales). La FCC de árboles es menor a 5%.
- 5 Monte sin vegetación superior. Podría ser monte arbolado o desarbolado pero, debido a las circunstancias actuales (suelo, clima o topografía) no está poblado por vegetales superiores, aunque sí podría estarlo por vegetales inferiores o aparecer sin cubierta vegetal alguna.
- 6 Árboles fuera de monte. Riberas pobladas de árboles que no sean plantaciones situadas fuera de los montes o sin estar estructuradas con ellos, los bosquetes de menos de 2.500m2 de cabida, las alineaciones de especies arbóreas o arbustivas de anchura menor de 25m y los árboles sueltos situados sobre algún terreno de uso forestal.
- 7 Monte arbolado disperso. FCC de las especies arbóreas entre el [5 y 10)%. También terreno con especies de matorral o pastizal natural como manifestación vegetal dominante, pero con una presencia de árboles forestales cuya FCC sea igual a la descrita anteriormente.

Cuando el `Nivel2` sea 1, 2, 3, 6 o 7, la columna `Nivel3` aumentará su información con los códigos que aparecen en las páginas 18, 19 y 20 del [manual bdcampo](./ifn3/bdcampo_leeme.pdf). Es este nivel el que contiene información sobre los montes sin vegetación por incendio, código 2 si `Nivel2` es igual a 3.

A la hora de agrupar los valores de `USO2` y `Nivel2`, hay que tener en cuenta que el criterio para considerar un inventario como arbolado es de más del 5% de FCC en la primera y más del 10% en la segunda.

### Estado

En el IFN2 la columna ESTADA\*2 contiene el código de dos dígitos que representa la fase de desarrollo/estado de la especie dentro de la parcela. En los IFN3 y 4 se encuentra en la columna `Estado` en la tabla `PCEspParc`. 

Indica, de acuerdo a la layenda del MCA (Mapa de Cultivos y Aprovechamientos, explicaciones en la p. 137 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)) si la masa forestal es:

- 1 Repoblación
- 2 Monte bravo. Comprende desde el estrato y clase de edad anterior hasta el momento en que por efecto del crecimiento, los pies empiezan a perder las ramas inferiores (en esta clase las ramas se encuentran a lo largo de todo el fuste).
- 3 Latizal. Especies desde la clase anterior hasta que los pies tienen 20 cm de diámetro normal (el diámetro de su fuste, medido a la altura de 1,30m del suelo).
- 4 Fustal. Sus pies tienen diámetros normales superiores a 20 cm.

### Tipo

En la tabla `PCParcelas` de los inventarios 3 y 4, la columna `Tipo` integra una clasificación de las parcelas por según:

- 0 Parcela normal (arbolada).
- 1 Parcela normal, que por su peligrosidad, extrema dificultad, o exceso de tiempo que entraña su alcance o apeo no deben levantarse.
- 2 Parcela anulada en gabinete.
- 3 Parcela no arbolada, FCC menor al 5%.
- 4 Parcela eliminada en gabinete.

### Distribución espacial

La columna `DISESPAC` del IFN2 contiene un código de distribución espacial (p. 41 y 108 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)):

- 1 Uniforme. El estrato arbóreo presenta continuidad en el espacio.
- 2 Diseminada en bosquetes aislados. La masa arbórea se encuentra dividida en porciones que tienen una superficie inferior a 0,5 ha.
- 3 Diseminada en individuos aislados (dehesas)
- 9 Otras, o no sabe

En los IFN 3 y 4 esta información se encuentra en la tabla `PCParcelas`, en la columna `DisEsp`.

### Composición específica

Incluida en la columna `COMPESPE` del IFN2 (p. 41 Y 108 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)). Los inventarios 3 y 4, en la tabla `PCParcelas`, contienen la columna equivalente `ComEsp`. Indica la composición de la masa forestal:

- 1 Homogéneas o puras. Masas monoespecíficas con una única especie arbórea (al menos un 90% de los pies). 
- 2 Heterogéneas o mezcladas pie a pie. Especies mezcladas, cuando alcancen el estado adulto y la estabilidad, presentarán alturas diferentes.
- 3 Heterogéneas mezcladas con subpiso. Especies mezcladas, cuando alcancen el estado adulto y la estabilidad, presentarán alturas diferentes.
- 9 Otras, o no sabe.

Los inventarios 3 y 4 contienen información similar dentro de la tabla `PCEspParc`, en la columna `FPMasa` (Forma principal de la masa):

- 1 Coetánea. Al menos 90% de sus pies tienen la misma edad individual (ejemplo típico de las repoblaciones).
- 2 Regular. Al menos 90% de sus pies pertenecen a la misma clase artificial de edad o misma clase diamétrica en su defecto.
- 3 Semirregular. Al menos 90% de sus pies pertenecen a dos clases artificiales de edad cíclicamente contiguas o dos clases diamétricas contiguas en su defecto.
- 4 Irregular. No se cumplen las condiciones anteriores, en cualquier parte de la masa existen pies más o menos mezclados.

### Daños

Se marcan los daños que ha sufrido la parcela. En el IFN2 estos se integran en las columnas `DANOS\*` (p. 109 del [manual](./ifn2/explicaciones_metodos_ocr.pdf)). Es información que en parte coincide con la localizada en la columna `Nivel3` de los inventarios IFN 3 y 4.

Se incluyen hasta tres combinaciones de daños. El código comienza con una letra asociada con la importancia, después el número clave del elemento dañado y por último el código de las causas productoras.

Tipos de importancia:

- P: Daños de pequeña importancia.
- M: Mediana
- G: Gran importancia

Elementos dañados:

1. Corteza
2. Hojas
3. Ramas
4. Madera o tronco
5. Frutos
6. Flores
7. Guía terminal
8. Copa
9. Otros

Causas productoras:

- 12: Fuego
- 18: Rayo

En la columna `DANOS3` se encuentran las mayores concentraciones de puntos sobre incendios en la base de datos PAF. Los puntos con algún daño por incendio en `DANOS1` y `DANO2` son pocos y la mayoría fuera de los perímetros de los incendios.

```SQL
regexp_match("DANOS3", '[A-Z]*[0-9]*12')
```
