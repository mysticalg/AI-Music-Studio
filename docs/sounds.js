// Phase Lines rendered in Mutagen 0.4.2. Each waveform has 1440 8-bit amplitudes, encoded as Base64.
const instruments = {
  "AI 808 Machine": {
    "slug": "808-machine",
    "first": 0,
    "presets": [
      "Classic 808",
      "Deep 808",
      "Sharp Electro"
    ]
  },
  "AI Bass Guitar": {
    "slug": "bass-guitar",
    "first": 3,
    "presets": [
      "Finger Bass",
      "Pick Bass",
      "Muted Bass",
      "Round Bass"
    ]
  },
  "AI Bass Synth": {
    "slug": "bass-synth",
    "first": 7,
    "presets": [
      "Sub Bass",
      "Saw Bass",
      "Square Bass",
      "Picked Bass"
    ]
  },
  "AI Drum Machine": {
    "slug": "drum-machine",
    "first": 11,
    "presets": [
      "Classic 909",
      "Tight Club",
      "Dusty Machine"
    ]
  },
  "AI Flute": {
    "slug": "flute",
    "first": 14,
    "presets": [
      "Concert Flute",
      "Breathy Alto",
      "Whistle Air",
      "Warm Low Flute"
    ]
  },
  "AI Lead Synth": {
    "slug": "lead-synth",
    "first": 18,
    "presets": [
      "Saw Lead",
      "Square Solo",
      "Soft Lead",
      "Brass Lead"
    ]
  },
  "AI Organ": {
    "slug": "organ",
    "first": 22,
    "presets": [
      "Cathedral Principal",
      "Soft Stops",
      "Bright Mixture",
      "Warm Diapason"
    ]
  },
  "AI Pad Synth": {
    "slug": "pad-synth",
    "first": 26,
    "presets": [
      "Warm Pad",
      "Analog Pad",
      "Choir Pad",
      "Slow Sweep"
    ]
  },
  "AI Piano": {
    "slug": "piano",
    "first": 30,
    "presets": [
      "Concert Grand",
      "Felt Upright",
      "Pop Piano",
      "Cinematic Hall"
    ]
  },
  "AI Pluck Synth": {
    "slug": "pluck-synth",
    "first": 34,
    "presets": [
      "Poly Pluck",
      "Bell Pluck",
      "Muted Pluck",
      "Glass Pluck"
    ]
  },
  "AI Sampler": {
    "slug": "sampler",
    "first": 38,
    "presets": [
      "Dusty Keys",
      "Tape Choir",
      "Velvet Pluck",
      "Vox Chop",
      "Sub Stab",
      "Glass Bell"
    ]
  },
  "AI Saxophone": {
    "slug": "saxophone",
    "first": 44,
    "presets": [
      "Tenor Solo",
      "Tenor Warm",
      "Tenor Air",
      "Jazz Tenor"
    ]
  },
  "AI String Synth": {
    "slug": "string-synth",
    "first": 48,
    "presets": [
      "Ensemble",
      "Soft Strings",
      "Synth Brass",
      "Warm Choir",
      "Cinema Swell",
      "Studio Section",
      "Vintage Solina",
      "Octave Ribbon",
      "Silk Pad",
      "Muted Chamber",
      "Airy Tremolo",
      "Dark Legato",
      "Glass Arcs",
      "Dream Cascade",
      "Wide Overture",
      "Rosin Lead",
      "Analog Sweep",
      "Halo Choir",
      "Frozen Bow",
      "Pulse Ensemble",
      "Detuned Wash",
      "Ribbon Machine",
      "Golden Swell",
      "Velvet Brass",
      "Aurora Choir",
      "Neon Strings",
      "Mono Cello",
      "Nordic Bloom",
      "Cathedral Pad",
      "Lush Motion"
    ]
  },
  "AI Strings": {
    "slug": "strings",
    "first": 78,
    "presets": [
      "Chamber Ensemble",
      "Lush Section",
      "Pizzicato Stage",
      "Cinematic Swell"
    ]
  },
  "AI TB303": {
    "slug": "tb303",
    "first": 82,
    "presets": [
      "Acid Saw",
      "Acid Square",
      "Rounded 303",
      "Reso Line"
    ]
  },
  "AI VEC1 Drum Pads": {
    "slug": "vec1-drum-pads",
    "first": 86,
    "presets": [
      "Studio Kit"
    ]
  },
  "AI Violin": {
    "slug": "violin",
    "first": 87,
    "presets": [
      "Solo Legato",
      "Expressive Vibrato",
      "Studio Section",
      "Rosin Accent"
    ]
  },
  "Virus Synth": {
    "slug": "virus-synth",
    "first": 91,
    "presets": [
      "Init Saw",
      "Init Square",
      "Wide Pad",
      "Mono Lead",
      "TF Rectify Cm",
      "Feedy Seq Cm",
      "Rhy Arp",
      "Solar Systems Seq Cm",
      "Zipp Cm",
      "Squib Fm",
      "Infinity Dbm",
      "Rev UFO Cm",
      "Lazer Gallop Bbm",
      "Deep Solar Bass Cm",
      "Wavepad Cm",
      "Tweeker",
      "Poly Sin Fm",
      "Omni Cm",
      "Mystery G",
      "Big Sweep Cm"
    ]
  }
};

const recordings = {
  "afterimage": {
    "seconds": 360.0,
    "wave": "ciEeIC8lIyA4PxsrICAcPTRVUTlRWkBMO1I6OCsuPiQtIiIlJyYiJSQmIycnKCMjJDM0LShLQDlaUUYzKjdHNjJCVUc2Li94OC8sNzFBLChIIjM4NidHQk9RTUpXP05CWkZQN0BYYFdha7V356aCrYO2uqqFo5h/uImopKiI7JOyj4ekq7SDoKHAnoVrmrR95YSrf7uPs6x4n5SxfauaoKiJ4oyweKirs556np+veoKWpYFy04SygKmut36WgpK1hrG9v5Tpp7Cvi8O3u32fvr67lJG6rnzVqrWYj8G7p5eSubGTsKmR0I/vurOKz6ynxHjOmruKkre2nIHXpq+bwrm+mZakl7yNr6DIkuinrq2Rw7/Vep23m7yPi7m6kd/av5C94pbLqeCvyaea3rjAk9y/q73bvpnmkde7rIiGtrjEntfWvcDgjNiRie/Ruqnapcyomdvdu6Xfv9mS2sPU1KyLl8el1tSyu7Lkncqz7LbImbfDuteK4cq7mLnSh+uT6a20iqFqpsmO2Ny7veqaiOKK3dfBs+Kj0Liq3eTJoM+/2paI3dzYn56PhlpTTlRdWS0zTE5PT0lfVDAzf2BSamVxVjE3ZV5RUWNdZlJbpoLjh6mFs5y1t4amlbB3sJeFqoPafrJ4sayjo36Xn7R1l5O4k3CNjLOUsr7Xe6Ohl7SisrG4jqySfrGiqbjNlamYwaOlo82wjJGGsYuktcrIfJOhs4q+o8i8kKqcuJ3izbLKgqelxZ+s4NWRnNyUs5ihxNyrkrOowZiZmtOM7baXrqeSx7mEkZ2QrJlylrmD3p+poKXTjON93LO0rZXHlMiY7NO8ucuuluOb4afVpaK5maWZn8O2jNKgp6KWtsKgnNWwtaaOsdumi9axtqaxlcqrqXewvpuXsJjBmZ/KqZGxpaKIpZ3RqYqtr7KTkaWvqIKsuK+HmnnGQzQ0MjonLi8tQDw0PDcuMykwOj00PkAuNTVCSD06QDorKytEST0/NzMwLzNSSkQ9QDo3My1ORT9BPjo5OjJKQ0I9Ozc4NjRjfWZceIl8QS1ghGFxdpmKUzx0fXSEfYKASFxgbmJ5coxxWKeSic+Rw6m2ssaSiIWdwae+vK6U3J+Iw6fYpLSmzYaysamSwMB/ma6riIOgss2JqcG0gpGFq8OhqKixmKispq2KnL3Ao5+uzbKclK+mlqGsxZKWoMKxhbqYxICoiausj6evw3OquKC2j3uqso7WmrGeosWjqpGzorGYmOGS2JPrfa6F07eo04TolMqVpamiupHZjbOSzbG6soKyubOLyJrKsYt/ncewmrLbpIajtuCxqKnFld7fwMC944vLpOO4zp2l6bjBn9zLuJa83ZjtlNi6tYmKc8DDq+LduLzcsJDakuzOvqfXms67n9XewqHewdifitzR1KKoq7qd16XLs7vhms2d6b2cy53Os82S382opqjZnOOK0K6xjKF7xLqO2Iq0nbuItsqAv6i8npSiisic56K/oqK6odCHtJ65pJKzz6Wt7ta8uuyOz7rfrrPGmvHFv6LjxLOnvuWg3pDqsL+Wq5S2yqPu2sOypuKVxpvp0qKr57y8z6Hhs8eK6q2xzonp19WGnqfCrp3wzr6l0ZHHpqrepdGvybu6oeSZ0LSazZfklNa1pMm8lcDCnfXRwqmU2Yy/l+XWsaOq28HTp/KzwJrfppTTlNLa06CgqKjIiOuDtH26qcWkf5yTuYS1ra6vhNWBsJLVq7yQd3uScmaMdb6A14qMtH/AsLyCrJ61mYTBlql/dY6afXGTnbp6aoqhmGY5c1IzNztDPjQ1LUcqOCwrL0o+SkxLN1JCSEZOQkM8ODc1MTMtRDsuLj86Ny0wNS8vMi4qMToyMysbMykmJBwhLh0dGRwbGRoatJCQkHZoWS8hEwUCAQAAAAAA"
  },
  "slipstream": {
    "seconds": 213.3333,
    "wave": "XVFQOlJMQElPVUxCSz0wS0pgUUczOlFYRjk6S0xBM0NHQCs2U2doU1dgSVteVVVXT0hCTlZhXms7TEtVQU1TWl9cTlhbTUhUlWtfdZlxamJTmnZpdZeWW01LlmJefplvemlpl29ndqiwXnZzo2tphqJ3dWNXm3x5cpyiX1FUp4VrbqBueXRglUA4RJSYUoCZx6C9vaHI0JujvLHOoHLW08GtxYnvlKbFxrOZvIXhm4jNy6m3tKHDzKjJ1J6iwLHJg3PYzMCoyqDhoKa+4665vqvqkYjQvby9upvDu6HFy6Sku6/NoXnYx8OkvpHwjqzHz7abu4Pkoo/M0am7uKLGyKXH1Julv7TLgYHazLmjyJ3YoqbE4rS/wafzl43VxLnFwZi7s5TJ4JeWuZLFlG7LyKOVxHzknay6u7GZxH/1q2HMurTBtInCuJDJ3paYuqnCg3jL0KqVw5i/hKS70qKsuJLpn3rLzqisuqDKoaCrv66ms6PJvY23wq6HwKSymaSywaeosI+zuajNwqCUraXaraytwbCvtZO6tJGU4ta4tK65lJ20zqenrZCyv5TCu87Rp5vIo56rvq6ps6fJvpK3wbKJwaG0mqWvwaqvsI21wqXQwJ6ZrafXq62qxayvtpi9tI+g3tS4taW6kqOz0KantW6kr5O/usvBeWBfX3d9b2dTe39yX3h6d2lLiItpY5B1d2tcio51Z391YV5DhXtmYZZxgntoj25mY42EamdTh5Zla5p4dHJelH9zc5SSeHJalHNqdJeEfW9akYJ9epexkHthraGJhaKUmIeDgWBeX3KeeIGYzJPAtpWpzqqmuIK3uZSn5tidtZ6qjpDCwLWeuJW5uJK8wM3AsX6xw4+/3KifuYS2vJSk5dagwJGxpaPBzbmdsnm8sJy+vrOcoqjXpqmxv6yttZm6t5Oh49a2s6PCl625y8C3uZq0vJe/usvNuJmzvqPB57SquK26u5Wn3cSvwrC/p6TDuLuprI6xxajLubGlsp3nrLevvreyuZnEtZKl3da4vaDDla7YwsK5uJ24vpbjv8nPuJ7AvqW927Gou7C9uZmu2sWvxafLoqfjs7eqsoi4wKjetK+iqJHItZyo2a2qu4HIuZKl3taduqOtkZ3bs7qguZfGuZHXvMa+uYC3w5O916mcuoa4to2n28SQv5K7oKrixLiVqU6Us5vdqrKDint0dYmMeHJVe3iAY3eBcWBIl4Byc31/eW5Kfn55eIGDenlPh4hsaIJ/f3BSioaFb4GAdHVMf3NobXZ3gYBJhYR1eHZ5fH9IroWGjriclYZrrKGJi7udgXtcvp+TiriYhoFgs6WTg7epioN3wpqDgLedlothsquNfbqfg4ZjvJKJpbGnzL6KuXFkbYHBgYqWjnl4gYJ7hHFvfYB3dnJtT09Fhn1wcYF9enhah3FtfIF+SVhRlICAf4WAiXpjenN4gX1wSD5OgpiTlHiGhIF1koB6gYV8Xll1rm5xhKZ9hnJmpHBsfrzHZU5LrIlzebR0enBfq4NxdamnZIWJso+4eHR01plbrXKqgXTWm2lbr4isd29yn5VioEadRDefoHmYx7a8koTKzpmhvKbRqbLW0KmqvozxkHrIyJ6hvJjCwZ/Ky6i1vLbDnZfJ06SowK7RsMbVyayvxZ3ahY7E5quXwKPAv5bXvMbNyKzJjpnE1KGluZnNlb3by6equJjsiorLzKufvZbKw67Lw6++vrXSlJDL1qCwtZ/KlsbZ0K6tuqzghIW62ayWrI+vuJ/CubbHwKC/i2+vzpSRp4Gwi5qysZKYoXTPg2emt5aXqIKzq36toKSqnH+eeIGBk4BzlX+UgnqXfV9cjYKPdGpnmYFhel9oXlNzcXGEh2lscGRYQUJEPTkyNC4zLjAuMDIbCwUCAQEAAAAAAAAAAAAA"
  },
  "tidal-glass": {
    "seconds": 232.2581,
    "wave": "YA02YTwWXj4jXC0ZahY6Yz8cYC0VYDAadENLeFsqYU0ZY0oleUdIbWA0Y1caZlcoenJmiVlCcItNeH5QeHhth4ZQaIZGeo1SfH1meGJKZYpLhJFWjH9ceYpdZJZRf5NZfJxwmZVufZZymZFwh72Aq5lniMaAoJFqjbdzr4tjiK95nq10j7mAoL6Fj8B/p7yGlqaJsYt6k8CTqKV4hc6Jr6J/ksGCo6+GntKCvaV8rdB8uvWAocCRqN6shOetoN2XoLCTral9kal7tbh/osyEuqmPlb2GtcSHnLt5urWGirp6rLh5m7qHr7GtmdKLs7aHmrOVqKqFkbSGs7x1k9GHtauRl7yErc6WmsaKrLGYnK95qq10nLiGp7KVn8+CsauVkrmVrKeCmbGQuLeQpciLwq2Zir6ItbeDncWHw7SHkcWatbt/m76Ruquum8OStbGVm72VrLKMmr+ZuL6FlceNt7WelLmNrsyYpu6FwNqct8uIxOR8qOGRsOu9meS4ruiRmKdxmoZ4j45qsJBwkqSOm42UjJSFqoiUjZWSm6eAnqV2q7OAioewpKSjpqevrbCfoqefqYp8p6OIvKaFmcmSoZzYjaWTq5qlopiOl6SRoLePr8CgkZeulaimntCdsMeioauQqYp5nZeKs56Imr+JqaKdkpCKrJmmlpSZm7SQqa2Frc+JnYqzpqa0o8CzrbR6jJOKf4JshaWXg5CIlZyHe5CDXoB4cId9gHZqbox3cIp4f5t3coekfYOQaoyNg42FhY9/bn5jfpWUeY16eaOIc5aedoBtfYGDfYB9aI6NaqGLk6iJdHKJc4SKZpt5fpqPipmUgYWJfqiQgZ2Ij4p7eIeddGWIc3VYiHxmZoSSh3+LXnBafHWJdWyQd4SCZWtlqIOMeWpwp5KPhG9sgoiBkoiDfWlucnJenoZ0dox+d5V+ZYKLjYCcfG2UhHeIhXtupIZ2hnOAiH51f1pfq5B4hImHln5yl2RwpYVzl4pppH6BdX5g1qtzkZ51pqR7e6hkmaB5oIaQjJZqso+EjKWEoIW4ipiXu5iyj5iFs594oa+DvLmGp7Kgs52ZqKqos62ZnqmVpo99lZSOupyQlcKNqJ2ojZONqZepoJebn6+Iqa+KpcyhlJiymKSjn7KrrNChoKuuo4WQkJaZvZuLlLaUm5a1j5OYv6ybpp2OtLWLobWJvcaYrrbIsqO1lrWttMGgnaWSqot7lZOJvJySlcOGqZylkZKLqJWoo5mcobGMpa2HpMyXlZivnaacnbO2sNGZkqCJY5yUhqeJqaiQh6mVYKi3ipqVqI2op6ybb66TmKuVndOXqqugcaWdm667maqCgWdYVmRcTlNQUEcqYGBdT1NFb2dfYVIxdFdQUGpaYXNcVUtBZX1YREpHSGRmWVxGkHJhWEVJS3R9cWg7gn9jWUJdUHxsfXU4dnZsW09HYXttcHM7fHxnXktQUXp4g3Y6f2xmZlhPVIuEe39NfoJsYE9cV51yj309hXlxa1ZNZp+IiYFInJJ1k1ZPZrGIm4pEqMWTwZ+Ct7iOyayFm8ePwKmBrcmI0rCOpNqEwb2FscGN0N6JscqUreuug+2yn+GYnK+YsaiWkaqKurKPpc2Pv62Wjructr2XnrqStrGLjcaesr2YncaQsqyuodSXsbaKlKOXp6qen76cur6Ol76ZtLCdkbyZq8eblbaSq7aZmL+iqLuTmdWjp7qindCYurmQlrmXq66gj6uTuLOInMaRuKebhribqaubmbqVsa+JhbKXpbWUlah/rY+Wp8KKqJyCi5d4nYuCdKWJh4xkdayUjYhnc6l+aJOEeW5YX2tsWHZhWGE7anZSTEdOTWN5X1xKmoJnaW9zbmNNTFNHR0Q2ODs0HQ0FAwIBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "night-bus": {
    "seconds": 217.1429,
    "wave": "T0M2OTo/PkhNS0pCPTYXR1M5MU5ROTZGPkJGRlFJT0ZCL0tMNll/aVZhbGVob0hfcW5YUk1RSkNxeW5nZnFsb29SXX90Z2t1X1RFma96gnyoeG9ylI5hqnRomVp5aZ+Fb5GWunGFnE5vm5RsybCDpXfAhXdunKx3e3hqfpHEe7WPToJ2u4mBenaucqWIZINxoGnUqoqMcPGRjomExmSnf8GEaMV9yYdqj3vUjI+ZlLdwqoZWk7CGv8GOm69uzJOLtabBYJuYf4WjxoDKhHidjd+gp5+J1YGvXIaQh7+P7IyXlpjNkqCdmME+lpmqlmDIhZtQg5NmyYaPlJCte6ePg2OYmp/Fh9Oag8t+gni/tWqcg4t7qdmEwW2WkIXQm5F7m5uStmyDjXCqasGQm3hu84iRibDSSZXFg2Vaz4CwZI+Hhc6DlI6wo2qqapZ5pHKvwn2gcIHQk5yts5plool8sMSVlO50pIV8y6iuipR5kq5gkIi8q6nJlpVyvr2LrpKLYIiNjFR105l6vpCPdK/AiJWljHN6woNtgY52x8KNjaW0p4eh041unY6FU4bDoZa3cp+qxKShx5iPdXN8e3a+rmSjwcHgg7+RkZmxr3uffMtai8etuLKDo5/CjYSNk4iCv5KZcJSbr8qpk5i/uoKSkZ+ioZp3WFl69YarlpKdcrmFjI6whmWBj39mh3B0enFzfmhtd2JNTVFQXVpbTkxpWlhgYkYpdXNaW1tkamRnb2dHdnRsaWVTII1/blFaWVhhX2JOQGxgX19pUSmcfGlbam1xZ3J/T011ZmJvdUknvo+Igom5nZ6ee1CD0oipmqeUdM2TkJWhh4SlnJZjnoO9q5KKjKy+homes4WTzIxzMXW7pLOEooShxZyak4OOfImEh2yqpY2ortaTb8mGjpekjJuzuIBNzKusqn+RfY/Ph4vWlGplt4xsTIN2zJ1lk3usz46PoY1mip90Ul/Oq3mig45otOqHi6KSTGCRgFyefWuUwXHHmLzIko+7pld8lLJbccSsuLJ5jIrEs5iOjoZDp7duUmife6aXiY6uy3eDgNSIWoief1Jguo2am2GDftGiipqikWJzrYdWo3+IoLuGxLW8iaeRfqWBl32WSIDVjrmekqNtyI6Ti5mVfaeWj3OAjZy6k3yTqbhsf4y6npeYiJZWiqypm5FpoJvGkKCOi41+iG6HkbGUi8KTrrZOwYiJnp63jJGtqFGEwavDnHetnr2UsZmeiYPJhJF1k4/drKFmjq7Bi5SFmYuek4VcPHfDf72RiZVnuIanfZWMY3WAe2Oed4uecId4S25dYFtYXGVfY1tPTFJMSlZiURdmXWFbWF5VZFdaTlRpVERZWDkYaWZZX1dbV2VucTdDa2BlYV83HWZdXWdaYWFsaWBTWHF3Wk9PKxF5fmNVW2BcV0dGQF9YWllgZ0EshWdhZGpla2k7QlxlYGhlZFlMXZF1enJ+c258U2ByeHqPcGpxXHKJjop6eXZ9glhxnJF6fpOCeWHvwZiUl7F9eoCahm3Tm3y+TIlyxbGFqqzJgaahSIeMrYDAyZa3hsqMlryrw3yKhW59psl2scFVkYLlop6oiKN7qplFi4Kyf76tkKWByZuSqaPLYY1/sJiAz4mbhV2fh9ePgaGew3KxfVdym5SYt5KJtoPCfHxvoqt4n4lsfZ/NfaSJQ458xpqJfH6ldbiChohpqGfAiaqYgOqKjIR9wV+Ovqp3bsWB2m5WhW7XgpCQjKhqrGOTgKaAtcV/qaRjw4WhjZu7U4l5cnKOspCpcnWDerN7kY55k2l/S3d8bpR7n292YnR9fntve3Jpb1lZQVhVX3dWZE8uZm5ublFcYHBbSVFwYmFRUWRROGBaVFdbXmNgZVhZVk1FREpGNis0MzQ1GQYFBgEBAgEAAAAAAAAA"
  },
  "borrowed-light": {
    "seconds": 210.9091,
    "wave": "PWRaQ1VWRmBfVzsuLj5iblk5Vl5EZWVgTmxyZkRbWldsbk02JUVlcWZXSGdeUm9oZ5Oaopl5irqcpm5tQFyeraS5famZi36CXYKYlbCfaYq/oKtoVT2YgZmnmoCklpRvknyUv7Cfrruornuss0eSrYm70JBOtoqdo6+Tsbq6xJ2YtZ2x2KgxkZaVqrp7jaDVqqmqYM/Fs8CwurR9tJGhqpeXmKfAhcGqm6SwnpK7n7nAmai6icSUno6Dk6ezopuulMq7zone3Zuxt5q6rJS0qJqzlLbD3buNy5uqr6eNtMWlvLp+tsmN2rqKmqSqqbWhqrSxs6fQkrzVtsq5ur2fprikYsWhp9ruoYbApsalsaKvuMjJqb26jLjur5+1oqu3roymq+XFx76S3Lq/tMC9wIjImKm4oreL9buUvMqZrKaQkb+awMWOuLaK7ae4oLSmsK2jpLOuw6bClcrRrLXHp7u2tbSnkMKfn9rIxa7Irq3AraOtvbHPtYq5yIzasIOfo724s4u4u7vBmd2W79uzs6a9pY9/vahBkKqMu7h/TreUmqOil7zFssShnMKKvsSmjpKVlbareZyi2665mXTOlbDDtb+nhsGSpbSQmKapwo++raKqsqeXw6W4x5Ksr3rYk6aRipG1sbCoo5a8p7+Ds5uEdoR3g4R5fk5KW1dof4hxb4WGdmJqZUpggo17f396hINMYVt+l4RwfY96i4dYamBQhJ2CinqFeXmDUV1scHaEfGuBjHxmZWpdR3mZjXF5g3qCXmZtWJGZk26Uk32Je3RsYF6Bj4xplH2CnG1fPjhreJKSeXeZlHR7bW6Bo5+ehoGLhYtdakw3iYuQmH55kJJrhGlw0529sYelv32yune3oZioqp5sqpa/kraHwbykxLN8xq2wxrlwlsyrpcSfoq2zvJnFdr23pq2lo8KljLWmOrGckaLXhVCknbe/q1vAtryeocChfryhsoijl5aouneOsZ23x6Fmx7TCsrCyx5rjqaPAm5ery6uFqruzubmcbLel1LqLybSnw4uuo8Glxa/ApsGpxrrCl8/BqaDAlra9ksSncdWdk9DWrH6ywLqZxY6ov7y8pIW4mae1sHei37Koy6e4yKe2kteQ1sXQyK2ozI+l2aFHs5eksbSAVK+gvqKzZrO+tM2jvbaQuZG/nNyQmMOtmaCnn77RknvPn6uff6eMkZZbYEQ9i3+roo2VoJlzbGJgkbeip4iMmpKGXFJBPp2OlJyAhpN9Zl5ncreXpqGFnJ+6qW1ZTaSVoL+5pKWhq22Xgpa4nb6viaSGsZSHUkygnqjCl4qgoJdqkYKCpam7n6K6jbCQd0Fdnoirw4WJtb2hk6SBj5uppql/mpm2fHpOWqOLuLl/o6qkmZB7ccS0y8edt76hxMePwZWLx8eTkaOll8G7mXKVtLmrf7KskaBuhIWviKrEt6mjpqiMtZG3wKSlt4yxuYywkGqzlX/Qr75pvpKynrqCw7e3uqS3xYylsLJ3l7Wlw7iLr7C7w5jGhsG/srfZpeSancamx8+gm8rOqYG+nsG1oWu0oMnDvb24jL6ur6OjpL+8to67uqLEw72X1pa2xrS2w5a3m5LVnbHI162dvLa1rsmPm8fExrCMxrKgw7mdnc+xqb6kqJ+3w462kMa6u7y2nbiyo7ytZ9apmNTFvIC+qcivvX2qrby4p7u7prGuom6UqaO0rIaqrLa0lrmYw7yllqWkpI+woI+fqqN80qh6SJ+PsrmmZ7qYoKGVspp7mY+Te7+ci66tmYmfk7aulV+5koyLcXWLeoJmVzwqZ46ShnB4g35kXE5YhISOhlt5hoV2XTcuKmeCm35ngol8a2tgZ319dm5oc2x0dFE9Pjo8NDU1NjolEQwGAwIBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "magnetic-north": {
    "seconds": 229.5652,
    "wave": "bDRqRDZkOCxtOGtdOG9EO2o6KHA7bl00cT8ybjYmdDtyWTh1OzFyOXhiPadlZYx/XoFSoHo7omJ6k4JUhlSScD+wU3qejJd0UK1VNLlVg6Cfm2pRs1M6wlh7nKGXkmGxVTnBWaN+nJqZY79TOrVdqnWgn5BUqE43xV6xYKOkgVaxQ6+hm69uvLeXkNifvoyWscals5OT1qbCday3tI64ktqposiTvbiufreC4JG8wn/Dv8idxonhgLS/k67AvLmdi9J61MmRrLyuvomZwZTKx36/tLi8rqPf2NHEj7+TxMOOoNWivMaHwXvGvZ2P26myw5a0b7a7m5fXnMWlqriRprafpNyxy32zvKC0vpyb06fRctnAx3rAgc6q9cV8zb/Qk76d54fDwJzBuMt/un3af9LJuri1076lo9Z1tcGax6jEsJiT3qbJxpDJuKqvpKzX0KzGh7+Uw7mqq+ar2s6ewnrZuJq71qyt16qyhtzLsrnUv+emprN5ubOymtq+0IS9vK6vvaGP38Drg6nDyqLHkdyjrMSRyre/ismg04vJx4CvraqcrKzXe6/Djq+6r7Wkmd15urua1MG/xJqU1q2nwp/JscDImaresrDBoLeUwreCt9WuuciPtYO+icKs0KmMXlM2O1xdPTZSTTJNTkw8PT1RV0NCQVV3djY+RGRuSFU7TGBZPEA+WmZUYFZeQTlLW0o/SlQ8hFCHVYldgVd7akJ8Zpdyg1KLeo5PepJfl1qhV4hoh3FonVeXnoS2i3CsW0WkV6N3h76NZa9hSLdur2mLpoNpt1VDl1ajZqdmrmGUWremrcNq0cGRnN6tw5W7s7W3yYmy1JrXhLGyrZe4sMHBu9+GvLq0gcSH35vgyZajsKuauqLPeMTGla6rya6uitRswL2IrLTBrYKl3Ju8wYjLwMK2n6zktcPPjruYtMGTl8uixryDzpHFvpWR0LHpwpbIb8y+nKLhssCWnLmUwLuCmt69youku6mnxKibxqbMepu9pnq8itWvnMpmnrCmiriY1ZCmxYWot7R8uIvnbsbNk8fBzb+gn9F+t8CJt73Ev7Ol3ZLpx5jYwr7EmaPNp7rMj+GYub+IqN+64M6gwYHHtp6T2qmzwZK4fLixkpPbrtaJpL5wvbeantWlxIvFvqnAt5qq4bTmhbi51Jy/qeKmtMeE1sDLj7p7yaS4xYjavMyAvpjSkNnOibW0z7yond2Gx8eV1L+2wo+h2pmyzIOiusa9op3Jq8XMnayXq76ImdejrLqEu4+ljbGhsrvWd2JcZ19eV1BNRDpqXFVRVEtnX1JCbnNXSElZWmRnTU5naERNTz9iT1FSSm1qSkBgSVxRTzxGUlVmVU1ZVGBNTj6cYn5RcHGEZGpbWZNkhltybYtYdFM9p3p9rZKiiYCxeGejeaKGor50jr5qWr55s3iZqo2IvXFjsXCWb6COsoOmi7SqpcFon8OUkMusu5Cgrq+ryp2u2K7Ff5yztZeqqNO6o8GJ0cCoiLSJ5I3VuaGhvsOmuprRhNy4nL61vsiSpNFv28OkrLLBtY23yJjPxXy3uLK+mpXd0MHFsLOUsbucnNalvbugu5jKr6KWzbDAy5Czd6SxpJ3TwsWco76Atbqpveeu24zDw6y+xZi11LHJea6xwpnMmdS0qdh5rLjDl7673pXAyIK3uL10woDogeLKlsW/ucWdo814qMmPury3u4KQ1Jjfy5+arLKyeZvUm5+5jrmVpnaFr7+4ytFhrnutoKBYwks5zlunYayYmlS6QrmZbplZlJCPU5k+tH2AloRshn5Dk0B5XDaHOjWDN3pnM3VNNIA5Mn03dFo1bkYwbi0qYzlrSC5iPC1pLS4qNysgL2BaU09KRE9OMTA1LywsLS4lGgYFAgEAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "relay-theory": {
    "seconds": 217.0435,
    "wave": "MiosMC43NygwMjctLiU3PTApODEwODc0MTgsMT88N0MxPjc6MC87OjYuPkY6OUo/NTs2OEBLOZVnmJORjn1zYomXl4Zll46InIuEi3fIkJN+dGWfoomVln5mmrx1cpmFhJmqf6iWxY6T0HuujM6ok6Z+fr6lelySsaF7jbF+jY3FkZ2jda9xopFuqYedfoGClaSBp7yRimqIpbG3jLuhhJamuqKXnqmujnuixn2Nk5Kve5F4p5mSqWafvW+4hqSkhKiXtXuIoIysleR8hJOUgqykkrK0oIF6xIHCsMSnhn+AfqefeliRo42AarJ7j7KOmaSQW7acnoRtqJWIe4WVfqSopaGDgF+Jo5qreK2SebeOr46uqqWxe3un1IxnlbmybpannJSCkm28o2rKmqmkfKyQrXd7mYymgeCEi42QiZitm7qvmY180a6kn9exm5h4j6h8elesp4eEYLqAk557n6KUsKCom4BdrJJ+iYWapJ6rnaR6iZSgkraea7OVla6GsJezrpyxe3+5io9alautjZSpqJeWoZ2tkm+/n6mebKuQu32doJeqfOGEio6RnK6tq3zKmpLPn6WVlcGwmY9/i6hpfpavloaLtK2TmZ5doJ2WrnGmmXqslod7goyPp4iriqOCho6nm6moqpuUe7KLuIpuZGdiYWpnWl5OYV5jZF1odFtQWWNeaVhgXlZNRW1mXF9fSldkYFxGVVY7WlhcR1BdV2xSVl1ZZ2BmUEdIUVRiZ1VTSFVccnVeVlhhXHJlY15aYFp4cl9oa19ha19lXmplZItudWxkZlqKaGN7bHh0sH6je6CXlH20ppqZfne1oquTeJOeyLSZn5mGWaS7b4agxXqC8oiJlayyj8KipW6+lHOxnaGgnq6KgVtyhJNwV6mNr4h5sYGKlIuck6lrqamIhXOFooJ+f7eFf3OoupF0n6yXsKJ/rXqGo5+ok6+Dt6R+kK2Rq3K3i6iNcKSznq2eYJGujcWEn5SDh6O6YX6tp36D9YJ+l8Koiqybs7CigHKwmrGaiLWAhIyFlYpyWaSton5ouH6Lsoidh7Svp6OCe1aOoXqTkMd2e6uWpYCDg8WTnahgpmp0f4Oeemtoa11WWFNbTVBiYGJZTGhxaWFXY11paGZZWl9XdHdudXJhZ3R5cFxpaFtsgol6cIF5bnRneoeIaquUkK+Khol+tJWqmIlhtJankomSZ7ORgriBj5SqnYXDkLeJh6x7r36Wo5+ao7O0oZiCgZWelpLAkq6BwpS8innbhbeedbCcpK6tlIi5htyliYOKk6K+vpfDiIbzx4iaha6psqemktJ+kpqXsJCchLaQdJWIjolwr56gj3+xkpi9mkmnt56yf6CSh5Oci1qBqJ+CcqyXs4ubu4iVuZyxm4qCmqmcoIeskah6n57Oh1bIp5t9gbOEraGAn4+6s8SelZFaip+FiJ6/ZYzioY6Id7Cuq6CiccKUf76lppugrp2YgoaUonlas6SrnZW5gImUnJa6xoGvfKSMdZKtlYOZuJuJjay0tZSVwZHJrIG2n5l8kqaWroymrZGSpYmJiMWHpJWQhq2UqpJim6ytxZKzjnuEuJ1vkZi+mHvpiJaZnrOera2gr6adibKeupyQroSSYoOJmHxarpuYiHGyeY+thpSCsmq+npKCaIerdJWBrJN7qaWxkoWTu5yoq3e2lIaVrqyrp6+qu4OCp42tY8SMo6yDs56lqJRjn713w42nl36HkZ1ahLehkn7jf4GTpLKFs6ystZOUbKylnpWpjoN8fG16gYptfHdxZW6Bb3R0bGZWkF9fX3J2TYN1a2BiYFB6ZWFiV1RtdmJiXFVdcW9RTVFMV1RQUVRFT09MQ0RILSonLC0sMCoxJhsNBgQCAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "arcade-romance": {
    "seconds": 219.661,
    "wave": "Wjk7XCs9Z0kyKWU+MF8uLmRGPTNhPDJjODCJbVNVhl9NfUhRbEpkUIZXU2tWWX1gbliIb2OIVF2YZGJHkWNXi1pmi2tdYolmXIJPe5N8alWZaJTKY6SzXqGTj25jnqujkmmqm6mIn9R8xKt9cWO5dV+iXHqcandgo3FvmWlrnGWDYrVvXZhcba5xcU2ie26fbWyjeX1ylnFrql2Gv3qHe6BzaKVDc6V2g2Gfd2ieWW6Sb2ZZlZRorFxwqF10obatnKtirqJ7bmqhsK+fhrOta5Oju8Sls15xrnF3TqF8dpdwaqFyc2WUbWyWUIe3eXZZmm1ss0F1onF8YpRubKN6f5GHcXOLm4bBcY+mdXNqrnphpVeCp29wXZ9taZxyeI5okWKrbVqoXJuzh6iSrrCdp3pupJqigKOZpJdlirigxJWohqbhdbGvhaKdrXtspp+hs3V1nZuZhMFwg5+MiJvZrqOpcqyzkX9xrKWetHemvHSbpODeqapwk8WNvJC6sqSni4Spn5+Yu36YrXebxoOEZqOJnKZtqcpxtpelhIesl6LAia2hpZahv5K/tnONwMW2l7Vuq7J6gm2pm6Gxfo2fip97unZlnnTHvY61nbaum7Z5i6uRpIytnKmNdJfekNujq4zLum6vu4iwm7GWc7GVmsF4ha2ljonBeH+wfIa1sZ+ov3O0pYCLe62toLyHoqV/k6i8rqOMUEhHPzw9S0w2WkQ+W1hJTlJISEs+TFdJRTFsTUFeQ0dQSE8zW0lFY11YYFlIV1BVVF5VU2xfS0ZfTE1SSU9sUlU6cUtFWEpPV0dEKl5URHJbdL6IjZdogId7VU9+ko54hXCSfGBwuZ+wmr9wb7A/hKZ7dGabbmihWG2QamZii4xytmhvsXV0bbd6XaVifKN0dHGjgXqddnSado1wwZSCrGKRrp+9mMCqna2Mg6uinZe/eK2gdKe3gIVmr4mZtHKutXKxn6eLfKuhnreIqKSlmqDQjLmldY+sza2br2iosYuDZayaobBufaqLqILJiWufbY3uqKesrbOftIGUq7WpjLGZtalol+SdwbCniKS+Z7a5jaqnsIN+q52gv3iBpZ6PgL+DgLF7iqO5qJzTerm1cIx0qpKYxHepoXOkqcm9m7BmrdCTsZuupaWzhoipp5masHqlq3egun+FYKOAsuFyra+FqpuzgnWsoqG1jaSvmZ2yzX3LlGJYSlxGS01HTG5RVjlpS0JQSE1dSUEuXlJBa1deuIeQkmd5iGtOSG6MlnBwb5J0W2aljq2Uk1hKWUlNVFJeOGhNRHNWWF9PTl1eWUdpUFFwWl1Md1JOZlpeZlZUQHlnZnxwVmxZckWBYlyoZIrKl7KQtbGgspSBqKWdprF/qdJ0l8B8hV+khrTharS7d7GaoIt4q7Ous5Cjopqgr9h6t6x5haj1s52tdKS2gntrqpyfsXWGsY6mhL6KZ55zmu2kqrWprJytfZOqsKmPsJSzmmeb2aTHraWIvblg0bGOqZevgnevnpGzfoGXqpqKtYF4qn2BrcqxncR1rqR0iHCso5S7i6q2daifx8musWW7p5+nqbOxn7GOhayPj5WtjqK2a5+5iodiopGtp3Glt4ispKmCgaybr7SGm6mZmpTSfbqudZC0vNGgu2myqaSLdauTrrN7tqueo32xe2aqi6zDnqSguK21qYiLq6mpdbyfpJl3lr+RtqSngqzRebasia2itJR0rJqesHWCuKOsi81+i5+MiJndp6O5baquf4aBqsuqpnGYnWaOkea2qKNuWlRhP0xPSDNdUFddWFFTTE5QVUEvTFFMOVZHQERFQUVJMTBNRjZoZEtfV0teWEtIZVlDqLuXnYBpgJCWk4B/dHJ7cXJyZXFZIhQJBgQCAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "sunward": {
    "seconds": 236.6197,
    "wave": "OzUsJS0mISooLTYuKyUmLCYiIywmNSslIygqJiYnLDswJyYgJSclKCyXio5glpCJjnWXj5N9m4icnIeci5xZm6mRqHaXqZB3qYe3hnq1jbdeiLWdlHmPi5mFkpyPjXq/iLZekb2JunmSk5GAj5WPiJSSjL1hiLaT1HalupuRpJuJkX+pp5VclKiVoXCVrZuEpKa7l4GlnLxrk6ySyYmSvpaKxZa/ooCil4pllamfknyMy5CGv5PKlYnCkqZolJOOpI2TkouHmY2ii468l7ljnKiYjX+fq6GJkp2iiZimm6lun6GpvZapspKZu4+tm5PFo7Jlp8OXvYCfpZOSjpyumo+LnsJxnrWhwomZwpaPs5adk52plZRknriftn6hzZur0aiyyqCfmq1xw5agooyhtKiVvLOfrZPEoK53nL2ZnYqZyJiUx7jDn6K4rbZxspyjsZOslZ+a1KjLpprGpMSOoKS5oI6lq6GPqJSfkpm+l7uDsKCzs5fInp2hsciYnKCho7OEsLm2n4auv6Kfrp28nYyfm8l0m8e6wpeju6+YtLSepZe1op1woNOtyI6nyKOiw6KjobKfm6l6n6Ce0YaokGZhbZd/W044LzcyLS8xK0o5MDU4LzQzNTVfSEFCRjU4Pjg5R1pFOzo+PEA/OkJJQDk1OzAuMi8sUkA5Pjw0Ozo4L08/MzUvKy0zLzc0R0A7OjY5PDo0RVtHQVVURz9EVEBhSjxHSkNLPjxIcGVNX0hkSkxOTlBnVkNLTUBGU0xGc1NMRVVMPmVOQWhkRUpITURNXlFfXkFCTFlMSVNAPmlMRE5MSkVTUFhqW1FHZGZEV2ZUZmlGVERoV0pPVnR3YGVPaWBWX1xWd1pVS05QSWpbTGZXUlJdaEVKhU19aUhdS2pSWG1eYnFKZ01OgldvU0ZzZHJVU2RTaHRZyaSKw6HLm6HQpclxmr6mtoOduraEpqjFp5W8qcCDtrWu8ouq4LiT7qrjnajOpdVrp9mn0oSm6a2g2abqsJ/RtMh/qMSqwZ2us7GZ9a+igXOkebOFsLfQp4+kssignqKipJ27sb+LvZmzxZ2prqCSvKCkoKPNl8eHvcOmuouwub+npKWzr6+drNyGsc+nwJmrwqOdo7+jjaeqo62Fp6abwIiku7amp7a2zKGfoKyAyZ6jpZGguq2Tv7aZspPCrLN8oL2foo6e0pmbx7/DoKm7rreAu5+hsaWqm6aa2rPMn6LErr6WoqS7opOmq6aao6PUp6HNm8R8wdG1rp23trCbu8GPjKespaecuK7Bm5KhrJ2dnaytvp+bq8B3pMG8uqGsuaqfq7i3kqy8qZl0pNjBspGmvqqip6uhpralp6+Ko6KczIekwZOQv8W+kbWuwbmLrsG7j46nq5+nob+uicGan6yApaCsrqS2m6qwtLHBlLrAsriBsa6tupawxKycl6bZx7y0ssCMp6epop23oKSTsqqjj5zKpZBdbY60rKG5rdiuo7u5xqmgvLKItbKzv6DEnLSmxcLEmZS+n6SBuLS0xY+7ubSou7Cwtbuhoq6AsJSqx56jt7KdxayzkLDApq6Fp6yulZSon6Wms67Grsmmtq94z564t5bGpMGynqe0krHAxKeIt8W/xI+cvZ2MpLS2gq29t7p8sLetrZC9naWbsKuUqKTLo7V4sMShuZCqvqqlmK2qjp+SnMdxobKj1orGyKKHpZ6MjI+np5FxlaqRonyXr5WAoaLAmomrlrtvj62NxpyTvIuHxpm/oZ6ilYxnmKmhkX2Mzo6CvIzJiY3AlKhuj5GLp5qNkIeElIdmQUtOVGw9LS8qMSoqKiwvOTAhKiEjIyEjJjMuJScqJSQlLCEqNSwmJCQtJCkrcqN9dX+NgX9xTUg1P0I2NS0cDQcDAgEAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "salt-lanterns": {
    "seconds": 223.3861,
    "wave": "PzcwMURIS0U5QDw2PTQ5PzI3NEo8Ojs9Oz8/PEFISE1BOzk+TlNFSkQ6RD48TlVBOEZRSEBKTExBQkJASEhJTUlJVUdTRzc+RkRFNjpFPzxRR0xKRD9BPz40rI97e3mDmY6IaXKYa0lWpI91eYxzQaaKfZ6RjpCNlnF+lqFjxJyChoCDfEg80JWBiIJ8hYlxt5SUZ1VljHyFmIpdTpSLhaami4mOvHR0m14/tpPGlKF2bUjKjoCjkImMjbpseZl7PHGtmnyInYdL1n6EooiPkY+IYnuYbk/FgpWWj31gU9iUgpCQlpOUmFWqk4ZFirmMgrqScEZGZ1Rx0I+FkbyCgZ5untd+joZ8b1V12JunoJaRlJquhKauiXBX35msmptc2sCnrMCgqpqqf5W5l4rZk5qZoI+DVOKDkKObo6WRmn/VrIVlaaeSg62jclCwmbSv2JSnrKSSlNV05IeTyaGZhm7nipWts5yZn6aEnryXaYDTnIqSjmtQ3paToZ6Znpl0naygeeKhmaqWkI9c36CPoJe0oaOUjcCtgm6Lu5CTuYpMW3tyh33yko+T5ZK6hW3MhZWsgYJRfeKXn6mcpKarpIep0IqEa9GVopaUXeWlna22nqialGiuxYztsIuWnpF0YOCNjp2gpqaom4bLoXtpcrSVgqqZVEu0l6qfq6Sdn5mJqZp14JKgsK56fUzhj5OhoJWXpcuPq5x+dXLUlpiYh0Xhp5asppqbpISSy6txzambs5eOblrgiIull5qUlI6zrK58kHirmr6ai1dub3Jz0IyThr+CfJphuYSBcXx0Y2d9hm9/fXp2cWhXZlZWPT9kYGZuWzFcYVdjY2BlX1ZPV1tRZmtXVlJPNz9iWV13eXFtZF9dV1xWSWdxWnZqWEpwY2JrZGJkZD9lZV5XaWJkbFpePzpsdXBxZmx2cEt2aFk3NGdqY2llWTqLaGp3eXNmYzRfV1NFgWppZGpYQXCBbWtufXxxdlBlZVRCRIR7d3Z0SElYRUWTfnuLf3VybWGNd3ByeHRCSbOJh5GCfYmaiX2Rbktupn+ChpxI06WOtp6RmpmRcZOsid+HjIiEe2RA2piMlIOIjJBqsrCIbW6xloWtkldSuYqoqbh/mrF8jZp33sGkoZ+XfVXnjoShq5SdnreasZiAdManj5GfYV3ll7+qn5SlmHCWxH3orZerpY9nW9+Xj5mmq5Ccgr+zj3Z5toyZvZRbcIRvebDFmZrBo42Vf9qVjJyThWOO2Z2vnaimm5+Qu7B/X4LeoKKfrHfsnKuxtaqpopGawqWD6Y+Xn5yIgWHwlZmjm6ChpYzjuohVhryRkqmRV7mnocC5ppaztGiVyYTugKuqqoJ6WvCJkJyxq6ekq6Gyo4eH1a+UmJ+EW+22v7ecm5ulhbeuil/khK6fkItpU/KXlpSdn5yRlM+tj1+Ht5Obq6d+c3lok3LXlJnXqZbDiFvQhKSckoFic+Oepqa6n6Wrpp3Pn4Wq2b6em5uFV9usy8u3q6mmjaO8m4T1jZqqqZhtTOmPj6WVopqcmsa5qG59arqMv6WEUayoqsnBo5efsJeYrHhgxqXSmKZ1ejXhhaarqZOVoJ6PpbaHZ3jMmY2LoknjqZWumI6NmIt7kqB8XNeUoaiMgoBPz4uHmIGckZiYj5ukfk9kppWOool/UU56XX9ev5OJlcF/m4tqy3mAd3VxTVU+oYSFh5aIg3x/fHdmZCclf29rcmxhJIaMe3mAf3t+fDhoWlNPfXlrbnFyaTIyPzwzOT9GUD88NkM8MzE5MygyMSkxNjRCPzQvNTs7Pz8vKi0jLyg6OTMoKSkpI299Y1pjX2RiXVtaV1dYYFpUPDoxLiMwMzMvMyItMzI4MykkGAwMCQgICAkIAwQDAwMDAwMDAQEBAQEBAQEBAQEBAQAAAQEA"
  }
};
