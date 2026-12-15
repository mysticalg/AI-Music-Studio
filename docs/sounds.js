// Audio rendered in Mutagen 0.4.0. Each waveform has 1440 8-bit amplitudes, encoded as Base64.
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
  "afterimage": {"seconds":360.0,"wave":"bRQNDA0ODg4NEAwLDAsLDA0QFxETExITEhYTFBAPEA4QEBAQFBIPERASERERFREREhQUExIXFxQYGBYWFhUeHRYUPiIZGRhqHxQUFBYXFxcYFBMVFhEVFhYkIRsdGR0fHhkeGhgdOzgyNLiTp5xmxmeCqcV4aJCLwJSRf8p3q4q6p2eBq81pYJ3Nr3M2esNjvoi/knNxqMhqc5jBapx2cc1rt3TJdoWbyLpkc5bHZGtpsptgtGW+aHijzZVieprRoZOA2IGxmG7FdYy30nNmoc7IdUaHxoGxdriVcoSuyn5rm9qUrH941HG9hNCB0JNz3XTDi8+AYGvNsnWnd8F1faPKlXaLnuS9rYPMpKipftJ5kKzYfnmyoN5zYYDeke2c27199XXTg/qV2sZz6IDVg/OLwI/yw3Dof+ycyIhtiIjdb/OV5pfdl8O5duOO3IDmgsmwd/+D0nbzhM2Y8q2i3ItqhMyWvZuS6YW/edWOwo3pznqqf9uDtpy8nXnQctyGzaLEoGlIgNF4wZvmmrqVduFwvpXGiMGcvsyKvYrYhLKY07B4urDUjGd5eFI+Pj4/PBYVQDw7ODs9NhMUR0FCP0RGPBUVQ0A9PUA7RScwyWS2gr6Mf260z2hjmcyAoGVnxmiyfsFphJa5s2d5ncBlY2jDsGp3b9J3krPiqXa7sdOoopDTjGNycd97h8DNfHG0vr6IVpDHhGt3waF9fa3eeHDE15Cya5fSdHZz2oPRnIDBdHR02X+Cgt3DfbOOyIR9sta0a3ydxah5eLmcuql2v4B0pdaAc6+PxXhWe9OCuZnJpIG7d9FzrqPOjW2vb9h0vJDDlb6gbdl1wIjkhm5saMt1fZO/jMCZvLFmdpbPd76GuqpxfoTScLiIvJxteqrQdFCPxpJmeW/OdmW4u4lvub2xl22MwHZvhMGhb22ownpppeSSeEKMORUUEBIUEBMSFxYUFxUVFRUVFxkTFhYVFBcUGxgUFxYYFRUaJRwZGhoeGh0bHRsZGRsZGhwbHhsYGBgYGxodJB0cGx0fHR1cWFRSY1xXNB1cZFtYaFxMLx5jaltfaWpUN0VXdmVhYGZMNq2qcrh40nuFr86bfoKd4KulgNmGp5R11H7Wfch8u4nGxYZTiNN/gYG+o2Zxoc17db+8nZR8ltB+c4DSfG2mms10qLbpjG1z2LWAeX3Ih22jx7yBt7PTjYaG3aJ+f4fgc3av2HyApZ7Ta1V/yn3Fg9TBc5G44nxxqurTraR+z3PAldaizbuF2YHFlM2QboGH03G4dsSJlqjWxXSMpOeDpo6PgmmJe5SAf4+Ui3eCeLWEbI/ImO6zleyH6nTUkuyq5cyE13rjhOeHwKCA/3fWh/KfxaBnX5zMe/+W5Jnyw3TfdOqWzofjkr/PgPB/1XvzlMujcfykz4Vpf8Ceu6Wa5X7OgdCPq82A+3u8fuKOvpjLvn+7dNCKvcW4rXtPfcx0woDPn3t0rOp7uLnYi5N/cOF4vHvlfnmwzLtshqHflH1/0rWA/5zJgvqHxaHXvoLJguN87Jjkm4zafv965I7QpcWqclaJ34j/ocW4e/55xHP/ksuN0bB5z3Dvg76H0Kt25X7unPaGa2/PyIPVl81to46+qHq9g9J+w4bep8KYj9ZrsnfrkNOqhdR2XJHch8+exrdrsWvEfcmjyZx+t37RdtCWyKOllGryfMCe+ZFzaYHea8dv2XaJpMqsa3WduXaYfK6jbcdovXWIoIyBaX1+UDFCPMN+uYNwyGWUrdSCbZ3JuZmUd4JkZHl7cWV7ho1xYH+aeWErcR0WEhMTFBMTEhMQEA8PDg8QDhkVEhURExMVERMRDxAPDg4OERQODQ8ODQ0NCw0LCgoKCgsKDQ4LCwoMCwsLDAsKCwwMDQ4NrW1hZFxVSRcNCAMAAAAAAAAA"},
  "night-bus": {"seconds":114.286,"wave":"XkpBNiwlIBwbGRgWGhsbGB8eHBkhIiEdGyAYEA9Nak8/NykYeHlmRTYuJCMgHRoYGBkbGhoXHiUgKighJyogFhRXeGtSOy4drpmFfWppY1ddXFZcWlVbLCQcJydIbVxSU1NPTElbh2ZRSDIcuqGMfXJmYF5fWVhaV1dXLCElICZRbVtQU1NPT0lqfWBYRDUf/LqTcmtuZF5hZEYTIWFjUcaIZlgwJLO7h15VUiIhJl9gVEY/zJ9qYoeJfXZyYlNTTqScRikcZFdknoRyba2GaFRhnaOJanhn/sWQj2hgYqWKbWMpHmdsXE9NTUlwaqmmZIWBZkQ4KV9vXFNC9cScfXVnUWRcVklqoqKmYEAoo5Z4Z56LblJXW1ZlY1FGL4h7/bidjHhjYWBdZ1cnIWVgT6iJdV8wM8i8mXhtWT84MWNqWko+x5mBfoSGcnyAXlhVWaeZSi0mcFxphXBmYKGDdFtgg5eMY3xv7MKHc298aqR5eFQrNmJqWk9GVVJ8bqWxe4RzYks8Om90X1RC7dmdgIFmXGFjWU93hrmjYEAlrZ2Hd7OcfV1hZl10aF5ZP5p5/72Qc2tlYF1bb0kUHmBjUceIaVsyJbC3il9WaisiH11eUUc+xZ1mXoyThHhweVZRT6WcRScaZFdpoopzbq6FclZooKOIanxo/8STkmljY6KBeWYmHGZqWk1MTkpwbKigZImFdEc1LGFwXFVC9sudeXdlUWJca0tno6irXDwnoph8apyMbVFWb1lkYlJFLoh6/LSPdGdiXltYdlgcFl9fT6uPdVs0NMG1jXdbXjIlIFxaS0Q2xZFjXoWOdX19d1ZOTqSWTC4daVhllHxyYqaEcVBmhZyKa3tl7sGIc25pYqJ4gFonOGJqW01ET0p5a6OwdoRrY005MGpzX09A58KVd3xiWl5fbE5fgrShXDYhnJB1ZrWeel1dfF9yZVhROJh4ppZ4bGFjXWBcX1xeWl5XNiEfIyRMbmNSTlJPTFJdc1JENSccpZl4amVfWVxcXWBcWVpaMyEjJCJNcV5YVlVWUU9ycFVIPjEdsaGHhm5sXV1eXF9gXGJbMyMpJSNPbmRbWlZbW1leX1BEOzAhqJaBdGdnYlxfYWBgXFtcNyYlISVRc2BTVFlYXVttcF9KOy8k/7ufkX5mYl9ealweGl1bS6uOd2MyNMnLoHxucUM3L2VrXU4+x5qCfpKUeIKHf15WXKSWRSYebFxwinRtYqOEfWBnlpmUZ31u98mNeXF+a6R9gGItKmZnU0hGVlR8b6Wyfot8bF1FPHB3XlVE7t2fg4FnXmJiZVR2h7ikYUEmr6CEdrGPgV9gf2JzZl9fRJx5/72Mb3JtaWNmcVIaH1tgVMuMbWA4Lbu7jWVlazUwMGNlWUg/zKFrZIaKfnlzclpUT52WPyYVZFdlnYdxbayHaVZknKSIanhp/8OTj2liYaiKgWIrH2RmWEdHT0puaailZYSFbUw3K2R0XldE+cefe3RpUWRcb1BqoqGkYEEoopZ9aZ6MbVFWb1dfXlRMLYl8+7edjXpnZWBgaVkpImReTayMeGMzOMfBmntxXEE/OWhzYEs9x5mEgoKCb3yBX1hVWqabTTArcV9qfW1oYJ2IeV5kiZuNZoBw5sKGcGp7aaF4eFMtOWNtW09EUk97b6awfX9nWUA5OG11YFJA8suUeH5iWmFhW1BlgLGcWzcknpJ4abSYeVtfYFlyZV5ZPpp4nZd+amRmYl5mZGReXmFiOyQiICBQaFpSVVVVUFFbaEs/NyobrZmEdWd3Z2FkYF5ebGdhPigjICNQcFtPUVJRUVBfYUs/MykdpZiMd3NhXVZTT1BRUVNRUlNUVVZWU08xKyolIyQlIiMeIiAdHC0nJyUmJh0QCQcFAwIBAQEAAAAAAAAAAAAAAAAAAAAAAAAA"},
  "slipstream": {"seconds":112.0,"wave":"OTc2MC4oIiEyNC4lGhgWMC4rQjsuJyYoKiAeGxo+NicwKjk/OzM0MSwnKkA3OCgfHB8aLz0/Oj0xLCwpREI2Lh8dHx4vTElEPzgwLitDNjEpHiAzOjBKTT08Mi0vKSUjIz06Mi43JlZSRz08ODcxNDY0LicmIi4bTExER0E3NDE1OTYvLyckKCHXk4VfYmBaWm5mWllSWlo4INGkbGhoW11iZWxatWk7KywizJ57X2lgYmNdcFhbXVlYUSzGvHZxZ21eYFxyWsZ0STBbe9nNgG9sXl5cV2tfWFRYWlMtn86BcmZhYVpcbF2si1g2KjAm24yBdFxeY19zW1dVWlxTRiSlaDUZDwcSDkc9b51XKys8S+6uk319fHZ8b3M6756cdHVh2bxzeHx6YlmwcU/2wp19cHHSwpNff4pmZSR+d/GvkHVymPHimWosn3KPeWha7cOZg4632tibdXF8YYB6cmLkw4+Tc25A5I9tzaRsXl9bXdnMkZA7c1vvsYyGjIJvVLCx0eSTnH5yXN+seECPiG2hq4FC/JOrgoJ85ruTfX16aXlvdz/xqKZ4dmLWwId2e4VnNrF3V/DEmoJpdr3RkmN0hGdqKX508LaSc3aVwv+XaTGdco16aFzqyoCQe7qX/555bnlqhnxyYNTSj6N2bFvkt2/QpXNiVlpgtfadk1R1X+y7kImKinFUnrla/5mceHNm47aJQ4yGcnjEgEj3sKqMfXfdx42Bf3lIhnBkSu+jnnprYMHGhUKKgGtOrHRX5MWMgWBlt8eNZ2eDZ2UpeHHjxpN6dHWc/5iHMqR5jXtaStXLko91kL37oIBrd2t2dGRgsNKUmXFpVeO1bM6he2FKWE0t85KDbWte7LuIgYKJbF4czWX/spN1a2LMtoxqb5JvQb9yUPKvnX50fGtqXF1dWlRgW2FeW1tbW1EuSWZhYGJZXVlYZWdYMDEsJiMebGNhdmRhYF1pYVlUUllYOh5jYV5bXFphXF9gYDMfLCwpIWdnZmhmXHNoWmVhVmZhWE02XGRhY2FeWVhUbGNKOjo1Lyxaamhoa2xcYFlbY1pTVltWLVdrbXBjZmd9ZGJhViw1NCwqm8KKZGZhY2NfcGJhWlVXWTEe2pKAa2dhY19iaMObWzUlMSHbkIJxZWJfXGdnVlVXWlRGIMyqcGhtW1xhY2xXt2o7K1qC6K6IenF5Xl5XWV1WV2hXTibCsYV0aXVeXF1WVsB6ZEItKLTEfnRlc2FeYF1aXVVdc1cwdKBXJxdEJRYPEAyeiVFLM0NL8ZpUjYdtW1xiWtLQi5U+eGnhs3Rpf2xneqV+tfqglpRsZ9mifTqPgWhYYl5C66iJcnSv98mJeI91iMN/c2Dynph7j6jywX52g4FzRW1fTO2ooW1sc8jMhIKsm25nJ4Vs6MiLiHdswOGgiUCndFhdpYzv1peTeXZU65N/aoJmgZ+oatDKmKN+fHLuooOFhXZgW2Fdt9Oap0p1bOa3dWWEbmZ6fZ1O/qiUkYFr36d7So6ecVlmaE3rrpB1cq/z6Yd+eZpFx454YvC9moKVrePRf1KIgHNRaWZW5b2Yd2Z1u9CFc66cfGYuh3fdzJWId3BX+KKGRKZ3YWCmkdzrnZJ4dmDhpXlmgm9/o6p9r/iWq312ZOarhHyHdmBTW1Mt9picYmxg2rpzZYV1YXWBmUTyupCDdmPZw4xJe5FuPmJXQ+2ujHNspPHml3p9mVXCinFM572GioivyNCLc2RoX2JgZ2ZVWmlhWD8x15NxZ3NmXVhjaLKaZ2AsMSnOmHxzc2lfW1NgWFRWcFVGIah+PSRJOS0wJzQiqVxjP0VOxZ1+XV9eWllZXT4jIiMjISMiHhsdHBwcHyMgIiAhICIiIiAhIB0SCAUDAgEBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"},
  "tidal-glass": {"seconds":131.613,"wave":"2WgsLUO1dkhMHquORlsleK5TQygP1Ho0FUS0hzlRHqCkSUAiDbddQzER15NjQ165nFpeJ36wVUMqD7JtRT8T8Mx6VGObwmxlPBi0ZEQ2Eq9/Ok8Zv7dunZd52IpZT2C4dX2aXL+YRJ1isN+HkIyM03yOf1WxhTmkYa2kTKR3Ut+EjJOIy5uBbmG0mEeqb5m7VaONU+KohpqG1KZat2eipU6melPFZo6MWdWVTbyQx7SAcm9m2WWnu5TXh3y3mMimSsK039Zik3pX1HSTx4zrpkG/n9zXVb26j9yRd1tl2YZGvaXAtVC4sJnTX7u2mN6HhIRe1ppDwqTUsljJopjgfqzBpcyWemtxyLRgzK+Jx2Wup5HUjZjGlt60VadwrcxhnsqF63KWyI3xpnfOo+7gkodwYv9xrLCK/YhE3Z3+vZHitcjocrSUd3tPmsmxiV5Q56/K2l23r4vQiXSUqteGR7uhxLtcr5yA1mebyI/zfn7GjtqzTr+lxOBdssiM7X+ZwJ/MoXORnb27V7m1jN1vnLqb24pSypHcv1G5n5XnXLeok958icCg2ptJu5rBxIKHlY3adqG6mNeYSrmMzLBWxaeG8Gmmx4nhh4O7j92wULybz9xkrMuM55FqnJnqmU68ktbAVMyjg/hvnLqX8oNAzprkqU3ImanWW6/KjtSQnsmcwrSHk57PuWCvspLpfZ6ymNafasid5MdivJCD3HGovYfuf4fCjuiwYrivvdOciJySyoWwspvJnkrHsc++es+qiOV4rLyc7ZBJ0Znkpl7Kp6jfebu9pNWEdpai5K1PzZy7zGu1nIvUe6q+m+WIUr+P2rdawp185mmkxIPxmY7BpfSimZyY4uNqw62E/3mt0pj/rI3Xrem6btOmqppZr7eofFhJ2J1xbnppUUJAMjY3LCYjISEgHR0fIBMRY2lkYUpAOC8rIy8zKCAjJCUpKRsQZXVpV0xDOjExKyYkNTIyLi4tKiERbIOReWhbTUM9NjArJjAvKCQmKSgdi4+Wh3pmSTYpKiYkJX50Y2ZnZT0dfKmhlntqTzowLjMzLnl5XmRrdUwdc6GrkoaAZ0pFNzIxMmeGZGpsaFkuT6Ghk4x2Zkc2NDEwJiaHYWBrbWQlGpCUkIpsgkU7YzVMPCukc2iCb3I6J6KYn5p3dmE9TzhTTTOtimWLeXlUJpChoZ1+e2pIU0IyTjOoi2yOc2piJ5Cms66pmH5WXFVBXzyVk299fHmBMcjKdMmmjfqQbWt17olE06T3r1Sxl9bidbK7lPd8jJxk66tMy6LwzmXJm4T/ibu3mPaigI1w8MJdvqaS62jPvJr9nJHptumZaMGCc3FQuNGte1ip7KHjoEm+nb+4hYulj+FulbaS2olNu5HWo0zKq67zaqK0h+V7l8uQ2qZNypHY1WDEtpffl3yemcugWr+av7RXsb6X5W22uJDrl4a7lt+cVL6h0t5lvqiN5YCixqDPnYGHpMzOYsazkM16srGF5JNyzZjRtmDAibvhb6a3hPh7mMCL7KVs057a1peRjZLreJmpiueUScuh48WBvq+Q7WSrw6Duk4jAk9enVt+it91wva+W1Jh7j6DXqE66lsDKY7idiOFzsMOc6YBMxozZvlbFpJ7oaKOtg/F/lLaQzaN/mZi/wWO1pZHOcZ+4rN6sZ8aW18NftaWL/2epqIj+go7Jnd+pZcSjwcZ+Z2pv3X2exYe+nE60jMW6brusiuhslYdfXkArw39uPCq9g3ZvgntdS0c+Li4pICMzKiUoKSosIQ9pfod1WE9FODQwJSMhMC0nJSctJhqTo496bWZeY1xcWz0uKy0tLSwyNTg7QD43IiAdGRURDwsGAwIBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}
};
