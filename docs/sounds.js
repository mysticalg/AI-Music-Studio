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
    "wave": "eRwYGycfHRouNBYjGhsXMitETiw/TDlHMEMwLiMmMx0lHBweIB8cHh0fHSAgIR0dHiorJSE+NS9KQzoqIy07LCk2RjstJid+LiYkLik1JCE7HCouLSA7Nz9DVkNQNkU1SjhGKzlOWG1Uc7Jx3YRwoG61kKJxnoF6s3Wsh6t033+mdoCwlqJ3n4GygJZNmqlu226fc8GWi6dunYSqbq6Dgqpz2XujaK6VpH56on2ke5SVpG5ezXSqacCTpW6jd4WvgaWQrYjdkJKifLuXqW+fkK5+knWes2zOiLl7dr6TpIGwgquApIB/s4Xgl6uE0pSHrWLMjKyLeYm0m3HQirZ+wpKhfXusiq59poi3g9yNlKaPtpiwaqKOkbGSeZzDeOW70nib4X6zleGVsIp94KC5dt6qsZ7piYKxfu2bnnZ7qpm1gty2x6LifZ6Jeeu0pY/qhrh4fei8rJXlob537IW1vaF2oMeA0baV0ZDegLmb4Zq6h5jBoMJ42rCshJzMdrB54JWWfZFdrcV81LzWn+OCcrdw17icldqGvaqL1MK1g9KhyI5x2LvBrY6WnUdEQEVNSSUqPkBBQTxYRSgqaU9EWF9oRigtU05CQ1hMZTtisHTbd550s3+XpIOjfapzpIJ2pmzSa6VouJWhgGejh6ZjjJykbV2Zc6d6tqWtfaqGh5+Fvpamfq15Z5SLsqqmfKSIqH6iiLaneph2p3aHt628bqGLonLCia2og61+oozVrpiwaqyIs6WRnrOOhdR4oHusl6uFeKuHvn6VfqJx4YWBpYuombNsqpp5oIpgk7Zz2YSwdYXQe6Ns1puukXzLe7qA3rOujcx/gq5825W5j6aola2Aq6uteNeHp4B+tqqegteVonZ3tLyWhdKQoYO0lKydlWynoHqpk4Sffq2wn3esmKSHk4+Ypm2mm51+hp+om2ulkquUjIGvOisrKTAgJiYlNTEqMS0mKiEnMDMrMzUmLCw3OzIwNTAkIyQ4PDIzLSonJypDPTgyNTAtKiVAODQ1MzAvMCk9NzYyMC0uLStRZ1RMY3FmNSVPbFBdYn5yRDJgZ19tZmtqPExPWlBkXnNdSa14cMqBrYmunKV6pYGQsI2wmqh70oN0nZnPjqeIy4GchJmMorVyt5G5eWypoqJwvKK/gJV/jqeDr4modqabfbhtsqHBm52NtZ+AqJK3gKKmpHB8uqS/b558r2+lhJG7hJ2WrWeokZGxi22Wt3jOh7F9hr+frXqvi652eK99rZDcaaN+1ZKRrXHee6WclYyhvWnRd692vp+klmqxh7Nysoa7n312kL23nK/BkaSmp76rrsnCe+G/odyY4Xq3kOOZsImP3KC3gOKrrIOb7oKzheidn4OBZqy1jNi90qHjhXWfgeqxqozke7iTg9+9soXopLuCb+6tvZuTp7x40ZCuwpnbhrCI3pF/s4jKlK102LK0eZXUh7h7yo6ofIxyrrt50HCkgap8n7tsuIyugZOOfrSN2YedhaaftY1zsYuxloCUtISO6bC2lux3wJnpqpOeitmhvIjtp5alnN6LqHnnmLKBk3WesIfwtL2hifWKuIPpt5+M9aeavYbqkqR36ZOQvXj0tL57jKSwnYrlsLqF0Xa8i43XhaGa0Jq9ftuNpqSGy4a0etKZhbude6auhem0vIqI132xg926n4yN257ChuOOn3vUfH+/eeW6vIWZpKmtht1rvH6xlaueaa2SsHa0jKuQbM1sqYO/k5p3YmV4XmNpdbJxz25ztGnGl6V8sIa1gnWtgI5rYHh/Z115iplwWHKKfVQvX0MqLjE3MyssJToiLiQjJz0zPj9GNE06Pj1ANjcyLi4sKColODAmJjQvLSUnLCcnKiYjKS8pKiQWKiIfHhcbJhgYFRcWFBYVknd3d2FWSScbDwQCAQAAAAAA"
  },
  "slipstream": {
    "seconds": 213.3333,
    "wave": "UUdGM0hCOEBESkI6QTUqQUBTRj4tM0dMPTIyQUI5LDs+OCYvSVVdSU1ZQVNVSlBJSDhMRk9XUVxBQkJPP0tETk9LQEtQP0dDlF9TZqJ4X1VOkWVeY6uSVklGj1plaK9wa1xWl2dYabDCVltQlmBbcLB9Y1xVn2dqYraYV05Mn3FcZrBpd2VVoD04RJ+yU4a0xpDVoYu51ZaItJK0pnm816ySoX/vfY/Ft5eGr2/gpHK/v6SOq4XMrpC715KJtZyobmXA1a2SqYjFipyy0JOMqI7tmITLzp6ssIrUnou8zZWLt5O2oHy84a6SoYDufZTFs5eJrHPfpHy8vaiUq4zLpZC60ZuNt5ypbnDA1qaTrH7EiJqxypmRp43tlIbN0KGosIPNmYm+2JmCp3+0nH+3yZWBr2nog5G7tp2IrHXtq2i5v6uYs3LOnYy815eEqJWkbGu5xJJ9roHMdaS3xpKDrHronnC+y6eotZvTr4+qxJeIno7LsX2wyaecqZC6iJuuyJmTpnvNpYSwuZiPtI7JsZmuwJmXnoC+p4KS4NOXrLG6hI26vqqQpoDMromowrXDpo7Uro6owpeLn5LPr4K3y6ibqpK6iJ2uy5uYpH7OqoiytZmKs4zHrpurwJ6anYTFrX2a3tGVp6S8hJK9wqaPrVy+pY+oxbK2bFRSU2dtYVpIbG9kU2lqZ1xBcIBbWoxuZ11Ud3ZpW4NqVVI8d2tZU51reGtUg2RYWoyAXFpJh35YYJdwcmRQe3hkZKWFaGNOh19haK17bmBSf3Ztbp6nb2tTn7GGkaOYpY6Dg3FqaoakipajxYXEqoCvv56RoXbMoI2L49WOramVfn/GtKaMvX/JooOzt6vAmnbEynjA0JmJw3fLooGR4dWOrZKxko2rw6CKonXIpISysqSExI7Hr5muwJqWnYXErYKX3tOVp66hgJKzwKqluoLMrJCpvLXBo5bV14vE2qaPvIi9sIKa3MWVp5rAmZiszqCTpH3HqYmvsqORtZPRr5KrxaSZoofLr32b2NKXsq+igZ7Vuquku4HLs4/XwbjBpJTY1pLD0aGMwIjIsYSg0sWWqp3El5zZzqWTqHvGqofftKGUt3zLqomvw6GQqHPRoH+M2tKNsaqWgoXUqKiOwH/Mo4LWvq/An3u/z4C9yJaGyXbEnoCP1MeIsYywj5TTv6KBqUuxrYbYsaJ2d2tlZnd6aWRKa2lvV2hwYlQ/g3BkZG1vamBBbm1qaHFyampFdnZeW3JubmFHeHV0YXBwZWZCb2RaX2docG8/dHNmaWZqbG4/mHt4gNKOgXVmm4t4d7SOe2tVkYaEebeFe3BXn4qAetGvdXNlpIZ0dMd9g3lbmJF7dbOXcHRSsZKYobGrq6qOsn94g5zGkaamhmlpcXFrc2JhbW9nZ2NfRUQ8dW1iY3Bta2lPdmNfbHBuP01HgXBvbnRvd2pWamVpcG1iPjZEcYGDgGt0c3hsf3JqeXBvWVpbr2JvdsSEdmNYq2lab8HQWk9CqnNlb7dqeWVPp3JgZcGiWmRap3iyZ2Bh1oZQp2S1cGPZoW9KqnC7Z19jvpJbp0KhRDe2oIS1xZ3tfHO80ZKFxIzSo4a9zJ2NqYLdfGzGtZiTqoDUmofDu6SJrp7siYK80ZmMt4+7mKy80aGJrIDkdYa0yqyMpY3NnJLR1aestpTtfH7EzpaMwIPQlY242JeSpnTbcnnItZyVqoDFl5XCvamMrp71iH/AzpqPs5K3jaqyxaGNqY7WcICrwKWJo4Swm5LBx52orYvMcmCqyIqAlmy2hX6gtpGBkl/GcFyjoZKQmXCxjWuWqqeKiW2ianFxrI9ikHWVb2qDjGtXgGqUaVpbl39QeUp8VUqUfHN/hVteYVdNOTk7NTIsLSgsKCooKisXCQQCAQEAAAAAAAAAAAAA"
  },
  "tidal-glass": {
    "seconds": 232.2581,
    "wave": "ZgssZjISZDMdYiYVahEwaTQXZiURZygVbU0+eVQiaEkVaUIdcEI8cVgnakoVbE0ec2VUkk43dHg/iXBAcnNalnBEb3U6hXlGdnFUjl0/bHw+hntFdHBMi3tMboRDiIFNe4hdo4NbgYVemIBdi59kloROeZ9poH5WjZRfj3pSc51ksJVik5RpjaBhfqJmmpRwlpVxt3dllKN6tJFei6Vus5FhiKZrtZRsrtJpyrVps9xmxd1os76JtuGUn9+Tm/VvnZ55uIxomJJmtqBop61rqZd2mqNssqR1nKVlp5lvkaFqwZtnoKJxpp+JjKNrrqNvm5h8to1vl6BuuKRmm7FwqZl4m6Jrs65ylLFzvJyBh5hmpZhhk59snph5m6ltpJl3lZ19wIpsnZZ0w6B6qK1xr5lzk7But59xm6VxsZdwlKd/w59poaV2p5qFjax7rqR5nJ56wJN2nap/xqZxnK11s550lbB0uK15r/Jv0Mx+uett0+Fou9SNtd6lo+iUrfRurJNgzHlkq4JZx31esJBlz3xvsIBnznhzpIB11ZBqsZRj1KFrr4CNxY2Jq46AzJt6pZSA0Xxmwolx0ZZvrqx5y4SpnI16zYxsnYtwxpJzo6Z11KeMo4aEzpF9s6uD2qyOoZh8v4BmrIpyx4lvpJxp2ZV2rYJpyIR7s4SC1Zh3qpttzrF1uoCQwY+Jt6uB0pdigIBvdHVXboN7eX9ygINteHWDTYRrcHJiemdYZHVlXHVpb4NjZXF6b2t4XItxcYJ1cnZpaHZVaH59aXtobIJwbYdvYntbaXNpeHJpcYFxWIp8ZoZxfGhubG9tV45mc35pfoF4eXthaIZ2fYZydnJmY2+CYFRwX2FJcWdUVG15cGlzTVxLZ2FxYVl3Y21rU1hUi2x0ZFhcinl2bVxZbHBqeXFsZ1dbXl5Og29gYXRoYntoU2xzdWqBZ1p7bmNwbmZbm3NhiF9qgmhhelBPn3djfnFwjmhejVZeuG5fh3RWp3Nrgm5RvJtgkZRkpalliqtdro9lzXd4sodazHtwr45swHuMqYR0yYeQp4t06ZJjwZ5x059yu5+G5ox1x5qD6Zd9p5l+uoZqrYx2wo50pZ9t3455qoRiz4CDvYZ+yZ5xsJZzxrJ/p4WC0Yx7s5eB1q2UnpeOvYN4r4iAwYxxp6F1xIWbooN0yY1/ppB465xxuJt11ap/wKOH3JOEs6KE5ayEtpF7u4FprYlywol3oaBv25F6q4RizIJ9v4d5ypxyr5NzyLF2rYiG1I97uJaF1bCWipNyWIV6m49xhpJ6mJp3VpCdnYxtmn2Kkpt9aJx5qZl9j7V9nJiOa5N7rZmRlpRwa1VJR1NMQURCQjojT09NQkU5XFVPUEQoYEhCQlhKUV9MRz42VGhIOD06O1NVSkw6d15QSTk9PmBnXVYxbGlSSTdNQmdZZ2AuYmFaTEE6UGZaXV8xZ2dVTj5CQ2VjbWIwaVpUVUlBRnNtZmlAaGtZUEJMSIJedmgybmReWUdAVIRxcWs7gXlhekdBVZNxgHI4uKV50X1su6h11ZtsrKdyyZNgwKZw3Jlztthswbx2uux22u9ywLqMuN6ZouCTnPVxmqB/uIt9l5hvuZt1qbB1p5Z7laOBs595nKR0qpZ2k6d/wqB5pKhxpaKFjqlyq6Nxm5N+uoyHoaiCx6Zznqx1vZmDkqt/uqmEkp54sKCBhKWNrKF3mKeLrqR5iLF7p6lxl598vZKHk5J8up10nqt4p5J9h62CqJV6hZx5nJNygZZ9qZt1n5dsmYFznpx3pItre4RjoXRtc5JxknpYaI57hXVTX4trVn5wZFtITllZSWJRSFAxWGJEPzpAQFJkT0w9f2xWV1xfW1FAP0Q7OzgtLjErGAsFAgEBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "night-bus": {
    "seconds": 217.1429,
    "wave": "RjwxMzQ4OEFFQ0I7NjAUP0ozLEVJMzBIODs+P09BRz47JkNEMFRyXk1XX1pdY0FPZWJPSUpIQzxnbGJcW2RhY2NJUnJoXGBaVUs+oaNsd2+DXGpiloBWmnldelFvWKh3Y4J8lWOUjEBig5BwhZB1p16xfmpkn4hqc2pfcpKob5FxRXVlyX5ybXeCZ8JmS3VjrGKYimh8XsyBiHt3llOPcrBvXsVogWRffGXWhYyJhJxksnBNi519uLSCirFiyoSEn7CBVpCIaXa3t3OpaGuWbs+FlY51n3OqWH2AdqaJs3+CaH7Tgo6MiNw4hYyXhVbNcuV0f3tb13t+hHrna7lsc1h/o6bRmb2Fbc9wdGus11qTcXduobZ232yDgXjcg4Bu0LiDzFdxfmStXd5ucE5j0HmGer/BQYWyglpT0XLhY4N6Zdp1jX/WqF67UoFslGar5nCvc2vQg4mvx6xalHputLaQhNlolndu0ZWnfMyWg7RWhXqhmJfuiWxgw6GHqoK4hXp+hU1pvIlv0oCCaMGleoWKtXVtwW5rdINprdZ6d4vBhXmWt8hqjYF3UHi0ioHbZoiBzpGGp4izaWh4bnuqmV2S8JjGasKDgYmPvm6Gb69UfNmn17Z1j37IfXaDebF01op9ZYSBib6uiH2hvXeBgZbFkIpqT1Bt6WnQqHuMZriRfX+FrlprcmFagWlfnoxah1tha1hFRUhIU1FSRkReUU5WVz8kaWZRUlFZX1lcY1w/aWhhXltKHX5yYklRUE9WVVhGOWBWVVVeSCWMb15SX2FlXGZyR0VoW1hjaUEjw3Z1dXu8jI6Nd0h1u3PSjZWFaNODhIV4tHariHZYjnWkzoOAfZrNeHyT1qyEsXJVLGi5jdJvi3d6yniJh7etb3x2emCogn7ejdeMi8F4fXPAnYujn2BF26aT0HJ8cHDHeXueuYtarG5qRHVptddfiGmSxXx6mauSe4tnTFW8omvjeIRdvsh5jISyflaBckyNdmJ5z2XOb8W3goKZt5Rveo9bZdSRmMRshma/n36Ig7lvubJkU12PcKHGa32nxpt1fLjFcHqBclBWuHxr0FdyYcCce4uHu1domnNRnG9vzshq46jDhY+Bca5ziXClSHPMhc64eo1ixXWEfYywcKSHeHRzfojtyG+Hlsp5cYKb04eIem1Ie6SNyq9eiW/PgJZ/fbFwemN5dZ2HfNupiL5LyHR/j4S6fYyzhU12wYfdomqSd8eFjYmOsXXEhn5og4y90bFggYu8dI13jq2NhHdTNGq9dNB7fIVdv3eUbHmvWWt0elmaXmnfeJyLS2JTVlFPUlpVWVJHRElEQkxXSBVbVFdST1RMWU5RRkteSz1QTzMVXltQVU5RTlpjZTE8X1ZaV1UxGltUU1xRV1dhXlZKT2VqUEZHJxBscVlMUVZTTj8/OVVPUFBWXDood1xXWWRaX141QFJaVl1YWlBEUoJpbWZvZ2JvS1VmbG2AaV9lUmd7f3ttbGpwdE5ji4JtcXh0bFfQj4eQh7+KZm+Xc2HQgG/qRHJm0o53mI/oiaqXN3d/n3K59YavaMyVhaax4H2Cd1VvsbNz1b5MinDOnI2WetB4pHU/g3WmdOvAjG500IyCl5LNYIRylYNpunrlpFOFb8h1eIuB6mavgT1rg56ezqd6uWbKem9jn8JrkXthcJ+9cumhPHls1YJ9b3PQacBdcXlcrV3glYODW82Ch3ZpkFV5r4xrXcdukFhNclrUcIGBfolfp2GKcpV7sbNyq6BYxXiPfqR+SnttXWafm4GNWnR8YZ96gX9od16GR29uYoBue2hiWGZwcW5kbmZeY1BPOk9MVWtNWkcpW2NiYklTVmRRQUlkWFZISFpIM1ZQS05SVFlWWk9QTUU+PUI/MSYvLS4vFgYFBQEBAQEAAAAAAAAA"
  },
  "borrowed-light": {
    "seconds": 210.9091,
    "wave": "OV5UQFFRQlpZUjcrKzpcaFQ2UVlAX19bSmVsYEBVVVJlaEkzI0Ffa2BSRGFZTWhiYZqJpK2IgpqPrIqHSTyqopOkeZCOmXCRY2ifiaisen+mjaGTfUOvmJqSq3yDi6lvrp6X0KiY1+GwimrG2muWyn6juLFWqpSatLy2p8O0sLGjoX29pdZWmbiCoL6Fq5bHibyxWMa6qaHryJZ2w5ThpnjDi6a1h6uxeaW5lbDOjK61nKivhdCTvptuuqCpwLmDh7mi5IPk0pWm3qvZl33N5aSveb/CyMmNwYOhwsi9kcWmvLiMqbJy09GcocCkpais0ZG8pJ7PksbJuabTyreRftjjdr/Ue8vToYbGn7uxtbOlycbBubG/iMjKyKOVwZm1s5WxnOC8wdSl0Km1ncnaoIHKq+K7j8SIz8GZrMF/qrKYuMeZvMCprcJ1z5PSp5K/rKWtt5Gk3Zm7i6fLlbHVsMqtluDgl8WJzs/StZjCsLC1t7Suza/ItYutqHjRyqCjwJmzuZvWk7ComcKs76Snq+Xdpndu1+Z3k8mBsMqIUquGm8K5u4/HsbGto6GDyZnEmIG7gqq0hLmP043CqGG6p6Si7MyZf86X3qt0wqCrtpOrrnmyvp61zJWtq6G1pnm1iciaaresn7K7f4+rqb57t6t9b3xwfH1yd0pFVVJieIBqaX5/cFxkX0VaeoV0eHdzfHxIW1Z3jn1pdoZzg39TZFtLfJR4g3J9c3J/cFhtam98eGV2g3Vgd3tYQ3KNhWpye3ODW4VoUoiQhWiMjneCdIB7YFl6hYZjjHV7jWZ8QTdlc4uKc3CPi2ydd2Z6mZWUfnyEfo9YkUc1gYOHj3pyiIpmnnJzvZq9zKWtt22zyZTauYujqqtjq5TGnNGCptyaqst93o2tk8x3m+CTraO9w5mm0I/slsXIoaDQnb6OkLviXNi4fKfkgluhgsK8qFWvz6+T19OWdLCT8pKk6IavxX+ymYTDy5xixZu04tisx4nJn8LPlbGjwK+CrLB8ysSdbdaQwuGx0o+mnIXNpdravbKruqye3aDSqLbQlJzwm6uwg7vfi+G7k8vHqHOku8ahvYaz2K+33Ivhk6ax64am3puhvaLZn57IjN2E1LHKtMOuvY6mv8Bc2biFqq2BWp+Zx6zDZqTNpbnU3pKJporbnNPYibewg6eVl8/1nZTXnKGWeJ2EiI1WW0A6g3ihmYWMl5BsZl1biayZnoCEkYp+V00+O5SGjJN5fot1YFhha6N+oq2BlJiXl4+JRK6Tl6nAmpOXommVgHGvl7jkhYeEj7Ceaku2k6GqoICUkZJpqpelsKOiuZuhi6yNnFlRs5WlsJGCjpSXno6AoZigrb17jZSifZVXRKqRnb16hJ6coqB4a8+6u9y2qNiFwNOUy4mqwbGriYWfs6LCkWmYrrCvnbawhaKdn4apoKK7naeNoLyyr5io0Jqd25Sjv36u1IfCrHm9tKpnrpDCosJ8u7a1r+PEu5Cdt8h+lrqWtsKUxZ6z14rQgajisJzzp9GVpL2e4M/OjMfimIC4j8/CnGrLoMeuxuizhL2szaekuaWxtYnDppHY18Sr0qSu58WsuYLBpNTMkr7ExqiPuKfErM+Zj8HBv8OjxLudw8yznsSxpbC1ro6t3Z/Aj6/FpbHuqK3LlbqxhMeufci8qn+wtsaoyXmgwbayvcu1mKm2uYCZs5qvro+spKTQpNOkxrqYi8+buXWkmbfJlLd52aN2SKWHvrKnYLiPoZbAx5Ntpn++hrrGlqKqsZuacrijkFqvioSDa2+Dc3tgUjknYYaKfmpxe3deV0lTfX2FflZyfn5vWDQrJ2F6kndhe4F1ZWRaYnZ2b2hibGZtbUw5OjY4MTIyMzYjEAsGAwIBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "magnetic-north": {
    "seconds": 229.5652,
    "wave": "di53VyhySiV0NXpqMXxWK3g+Ingxf2MvgUomezUjfjCBZDKESSh/NYBpM4ZlTpZmSoxIlGkxi1xgnWtDk0qMajOQV2GpcZ96QaZnLp9Laa19o3BErVssoFFgqIChaFesTC+fUbCBeKZnUbFBLaJStXWHrGdIpjguqFK8aoixakqvNq2VgMdri6NtecN4r3qAx5Z7qGN3xYKtdoncg2u7bd2mebtpodODZLtl6IqZw1+S4ZJxtWPgg4y9Xorgk7+Fd91xiL1ohd6EvnN84GqRwGKU14nAcIDtoZS4Zt6RlLRwdN91kMFo43uXwW183oCMwWzFdIqmanTHc6iHhtpthaZmguqZs32Y3H6ItGOH337AZazhj1vBXt6zmsJnquScaMBn4X+Vv2OZ2Jplv2fsfqK3covMobGOfL92kK97lbmPsXl2xYOQs3SY0IPDf43PmZa6aNOWkrxsjO2Gq8Jr4Xukt3aW2oiFt4DSdqDPfpHej76JddVpi8N3gNOUv36Y0nyIv2Rs7ZO7eIjimn2yY9eggrlqndWYZst024iIv2yFv4dxsXzDdoOncI7Vf6ePdepztbNppeCRtXZ02nyGuXuY04/HbYraiYzAcdiQjcRwldWAjL9t14KMdI+IwIuGSkEqL0lJMCtBPCc9PjwvMDBARTU0M0NdXSsxNU9WOUMuPExGMDIxR1FCTERKMy07RzsxOkIvaD9qQ2xJZURhUzRtWHhkg0lva5BYbHVgeFV+YGpplHRpmlJ5q4K6a2umWk+hVrB7h8FhY6dfT6hhunqJvXBsv2FOfVmWY5BvsXqgbrKofuJrm7NveteFuXua04eRzGiL3HS8eJfRhXLHeNOfjr5sj9aGXr5n7IanuWp/yYVvrGa8g5Wudoq5kLGObcJwgK91hdKKwneD0W2Zu2ajz4a6eobtmra+c9+VhrdxcuF7nr9d33qWwG143n2WwnLjc5a+cH7fh8SXfdlsmsBqfOuau3qA3Ht7tmx83nq/bX3ifF3AXd+qecBke8Z9Z6RlxoSErWKF14hkp27qfKSyb6Ljl7iPf+N1lsRnk+SXxHaK5HWRx2+c54zEcoHnhpfFa9mKjcVzhfGaucF41H6NsGt+z3yKrm/QdpGtbnnNfK+Oh+Rvj8FyguGBvnml3H6Ew2mW75a4g5Hipne1buGgj8Zuo+eZZ8Bc4oujwmSn45ZiwGLgh6zGa4napb+ae/F1n8BxqeOEtHx/3nWHw2d55I3Ab4Dif47Ic8yTiapubcd0iq5q4XmDamqFtpynYE1IUUtKRD89Ni1USENAQjtRS0E0V1pEODpGR09RPD1RUjY9PjJNPkBAOlZTOjNMOkhAPi83QUNQQz1GQks9PjF6TmM/WFloT1RHRnRPakdaVW1FW0EwonNou4u7cXaycmimdLCIktNth8JxabhxxIST14yIxnlonHGSeI+Ro3uohLCSh+FpfbRpb9iDtnp3zXx/y3WJ3X+/eXi7g2isd7ubfalwqNd9aqRk7ZafsmyB35R6tmXXea63eaLWjMqXid1wkr91iNORxH+S0mupwGWU1IC+d3/wnaW8dM6TiKptfcJ9mah9wYmUt2p1x4eGrHXZeYLGhnfYkr2XiNR1gL5pl+yQu32Y5oCPuXaP3oa7dIbWk3bNcOGcgcZyi9yNbsl+2JiVxm6P15FcxWL1faG4apjdiLSNaOBzgMBqj92FwYFx4XKewHR7xoikcnzGbIKvcNiPfmlfh7GqoqdUuYWMrWxLuD8vrFG0Z4qkaEWsOKacWqZlfZtmQJo0nIxlnm5UkWA2ijWIYTCQSyiINIZrLoRYMoZAJ4AxfWUvfVUseDcleCt1WCl0TidzLS4nLSgZK0xHQj46NT89JyYqJSMjJCQdFQUEAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "relay-theory": {
    "seconds": 217.0435,
    "wave": "LSYoLCkyMiQrLTIpKSEyNywlMywrMzIvLTMoLTk2Mj0sODI1Kyo1NDEqOD80M0M5MDUwMzpENJhtd5CDqHlwV4SUgntbnINuqm98gHLghaF6c0qshaC2iXNeutOFaJl4d4mIcrJ4uY2F7W65cLrliImPnN6cdFOCu6d8gch3e3/Lh5GPac1kv6ZlwnOEpXt5fb9r2buRem5/lp+yjtR8dr65u4yordGNmY6XuWWAfpGfcIFaxZJ/sleVtmfgacSih8KSkKCgh32/juB3c5mFe6SQhavDmYRu1XXNoLjVdniPtsuSeE+DqJF8ccZ1e7aHjqVyUcGuon5fx5ehk36FcMPYk7+EfFiBnou2ccd8dsp+wn2l0ZudjKyYtX5dgp6jY4bGe411s06oh2HGd8Kgf8R0iZeWjIbCc99+kpJ9fp6BoqS6kI5x1Muhnr3QgoeUfLh2ck2dtH94Wcd3hc1wkK9404jFoYFNx3+jsniLx6zZjLxrgoeYjKSzXr6JhsN82IG9yoWSjZm4nYNRfZung37QeY6Hx5qciGTfxKGVYcZ6mLSTmZDCat10qoRyi7ibo3jRcIfjq9SFm7fHgoiRf6Rkd4OksW57y6p/islTkKt7zW/Ho3bEk4Cir32FwmjbfrqAa4Sig5mzxZeEb7174IR0ZVxYV2BdUWJHWFVaXlVnaVJIUF5VYk9WVU1FQGNbUVZWQ05pV1M/TU41VVdTQEhUSGxJTlRQY1RhSUBBSUtoYE1LQU1WYmhaTk9bU3BdWVVRXFBqflZeYV1YhlVeVWBbW4RtamJbZVKKXltvYm5qzXN+sIeKlma8pbija1/HkLa3bY2LwtaIuIp4X6CGXpmgvXJz63t7oZ3OgoywrlfRfGiijsatlL2AdVKmf6JvT6h7voFyynCAmLOTirFdxbWPd2h5kmiee9t2e2rVvn91uNKYsKSFynx5oKe5jLqAyYNlpoaSqoK9erydeseoi6GsSoy0ectsuIaIfKh3VqatoHl563R5pMjOepalncaRgWeppqilmcZxeKWBiZiCT6ilqoJeyV2gr3WReKvBprt4dFGBqnOigLhse9eLynF4lcaQlKRdq2dpgIGuZoNVYlROT0tSRkhYV1lQRF5mX1hPWVRfXlxQUVZPaGxjamdXXWhtZVNeXlJhdXxuZXRtZGhdbnp7YMWAfLKGe4iA2pTSpG5Wxo+vnHyLZNmnd8N1jYqohXnUf9Z7gax6v3Oy0pCXlNHUmI90h4+cn7LFdI110Ym5iW31dr6CaMKElMKcg4DMcvO8kH1+h5l8tZKrgoTpvXSsgbrXnZuwcrlZg3uUuX2vg7l1aaZ9hZRm04yyh3nJoYGlpUWV2Iu+bbOEfIOagFGxwJp5Zdt+uYKRzHmQn67IcHt1iqrQnKPPf5OxhIe4elHjuqN1a85+vLtzlHq91Jy4h4NTe5Fwq5DFcHrak3ysc8eslqqyW8p3bZ+Jv3mt1ZeKdKCDknlR05K2jHfJgX+olpan63e4a8x+coeajpKeyZV7gMy7m4uPyYGzsI67e4hwkK93ppTGh3CRioaPZeKtwZd8aMaLoaxclpya3G6ygH13zYlgnY6ig2/heIOam8GLl5ynu5+Ie6SPvrej2nd4WJiAh3BS0KbGemnIdn2uh4dx2VXGrotzX3mebKB5yXJ42ZTIinuwxYGhvXLWc3qFpbKRx9HKoXGtioSsVeWBubB4x6SUtLdOlcJ9w2q6iHR5r4dPtqeXfXbcc6OOo7tynbS0zJOCYanCm5+PkHRwcGJxdJdicGxmXGaCZWhpYmVOkVlWVWdrRn1vYVdYW015W1hYT1JmcVlZU01Wc4FJRklET0xISUw+R0dFPT1BKCYjKCkoKyYsIxkMBgQCAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "arcade-romance": {
    "seconds": 219.661,
    "wave": "aDUtbys1b0osJXI3Km81LnpFQS5yOCx0OTiMYFBNl1tHiENQe0VbRopWT3ZMU4ZTXk6TcGCTT1KQZ1g/nFtMlVBjlmVUVZVkUYhMcKhrZE+aV4HVWpKrcoqElVtRrI2Np2CYiaV0i7Ruqad6ZVu2bluuUGuiX2RWsWZgpmFfs2Z1Vr5sUbFQZbdnaEWvbGSnY2ixaHBkmmhgo1V3t3yOdqpmWaFRabBzeFmsb16uVGOhZGtQmIhfu1lvrW9jjsmai6dTm6tuWF+wmZykcpqZdIWVq7SlqVRkvWl6Ra9ubKRnZK5haFujZGCiTXjAcG9PqWNgwEZ5r2lvWJ9pWrJncZl5YWahgXi7XI6pbWVdrHFVsk93oWdmUq9jXaVpaItghli7aVKpUIisfpSCp5yKoG5lsoOQcaaMkYlXi6SLsImoeZPNcJu+fZGKsoFftoeJu3BviZuMeMNhibGDfY7gm5G9ZJS2fG5nspOPtWWaomeFkNfMl6Fgg8aLn4C6mIu5c3aukY6GvG6Kn2CJ1YaBW7R3hbdpm8F3n4fAeHe1hZHEfZqOnYiRm3i0rXB/qMekiK9kk7RvdmGxhJC7cHudfoluwW1ZrGazxpidi8mViblterJ2kX25lpGKZobXk86boIC1xF6juHKYhrqMZrOBjsNydpyxg3bSZXOvfXWhupKVtmCctnF7bbGekLp1h5J1hZeokp56SkRQQTY3QlA1Uj44XU0/RVBAP0I3Q2VQPSttQjleO0BHQFUuZD89aldOX15ATkdeRmhRSV1gQz5hQ0RIQVFvV08zbEY9XUJETT9IK2ZKPGtPZ7GDfYhbeXmAU0l/gH5qiGODbFVpsJmbiLdpY61PdK1YblagYl2wVWakX2pWrnxmv11uq2RnXr93V7NYcaZtZF+wcmuhbGWzbntfuJiErFV/vJCnh8GYibd6cq2WjYbCbZiZZZfNfX1guXeCtG6krXKbjq52bbONh7J3lZGdjpfBe7amdYCX5JWJw16XsHJ0WrCEkLtgbqaEmnPJe2GuYYLvmZGYwZmMtGh5tJGcfreBn5Vhg96nuKOde4++VqTHeJmQunxvrYeMxHNwkJ6Eb9FtfLF+eJSumorIaqLIbn9jsIKJvWaYonCUn6e2qqZamdqLmYnDkJOsbnivnYKLu2+RkGmOxoZuXK1zmc5ulLB7lomybWWyhpO9fJObl4ehzmjAjF1OQVc+Q0Q/TW9UTzJkRjtZQERQQUctY0k6aUxUrYCAglt4em9LQmt7hWN1YoJnUVySiJmDh05CaEFDR0lmM21FPXdLTF5QRVNdUEJ4SUl5ZFRDeElGWlBpfmBLOH9ZWoFjSmFPb0OHV1GxV3zKlpV/x52Pu4J1rpONkbN0lsNmiM6GhlSvdZ7aXKC0gJuKsnVtt5SYsXyRj52RmdFtsJtxd5b1mouvaJCtb3xftoWJv19zr4KRdMp3YK5njeiXkaDBk4mxZXm0jZWAuoWgimCI06W8pZl8qcRVscB5k4O5f3Cwh4DAcnaFqpF3yW1ytX9wmL2Xi7pjm8JvemOrlIO+dpCsco6Yt6qpo1mhvIaRlricjax0dbOLfYW3eZDBZJbChoVWrnmcvWyLw3eXkbR6cq+GksJ4kpWhiYDja7Szc4Glu7mOyF6dt4WDZbh/k7hqo6aKkG/Ge12scZfHkZKOspedrnV/tIyWaLWUkZZli6qJtp6idZfab566epiRq4FfroGHvW91o6aYfcphhbB/fYfMkpG0X5iydnR0sbqZq2SJmWZ9gsOvo55hT0pWOERGQC1SR01STkhKREVHTDkqQ0hEMkw/OTw9Oj1BKytEPjBcWEJUTUJTTkJAWk87laaFi3FdcoCFgnJxZ2VtZGVlWmVPHhIIBQMCAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "sunward": {
    "seconds": 236.6197,
    "wave": "LCghHCIdGR8eIigiIBwcIRwZGiEdKCAcGh4gHBwdISwkHRwYHB0cHiGsa6ZHaqhrplNwpmthrmeubGWua69BbbhpuFdruGteuWvCaV/Ba8REbL9zqlpto3JoqXinbF/FbcJFccRyw1ZwonJcoW2ebHGha8RGbMF021mltntxwm+hcmW/f6hKbsVtslNxzXFltXbYcmSzcddYcLZ14Gduw3Vr33LFcmfGcaJKccR7olRu33BownTddGjGcsJTcZ9twGtvnmphq2y0bmbIjbVKe8Nun1V8vntqpnzGZ3Kyfc1acrJ42Wp9tnR31HK6eXPbeL1Lgd90wFVxwnR1nX3Adm2hddlRe7152nV3yHdqwnGgbXjAcZtMdr59vleD1Zult33SkYKre8lZjpd+vmF+vnp12YWte3XddrdZd9l6q1x53Xhxyo3fdn6/ftRVhaaByG6Kn35z64HNgXjgfcZqgcSOmmZ1v3lskXewdnTCdcdbm6mE0GiLp359yZOYdn/AgL1ie9qGrXV923l2tXnafGmpfNtTfMeP3W17woB31ISpgXXQgp1TfueCyV9933x2xoHFeouccb9eeo590leHbVFTan+MRDoqIyklIiMlIDgqJCgqIycmJydHNjExNCgqLiorNUM0LCsuLTAvLDE2MCsoLCQjJSMhPTArLi0nLCwqJDsvJigjISImIyknNTAsKykrLSsnNEQ1MUA/NS8zPzBJOC01NzI4Li02VEs5RzZLODk6OjxNQDI4OjA1Pjk0Vj45ND85Lkw6MU1LNDc2OTM6Rj1HRjExOUM4Nz4wL045Mzo5NzQ+PEJdREs8S1UzU1Y/XVM1UzNWSjdMQGJoSF87T1pAXkVAXURTPjpaN11ZOWtBSFRGYDQ4cDprVjZcOGBFQmRIU2A3Zzo6a0FjQzVpS11WPl49cmpC0pRq2ZXWkIrhmdZaoNSOx2qVz5J1vZLZmn/Lk9Rcn8qa9W+a6KJ29ZzpnZbco9xZmuWj3W+g8aCC4Jvvm4Xaotd5mM6c0HibwqZ88aOZk3WGjbRegtWWrFx/zZN4k4G9f3rAfd1hiaqA3nF9tHlx2X6peX7YfMpmk919vmuF1oqAqYLMjICegPBiiM+F3WqBxIZ1wZGba3nBfYlfebB6wWOGx56apobSmH+ofsxek5WAwGp+woN33Ymsf3bderZdetp+p3R723l1x5nbeIPDgNZbiad+zXSEm39y7YnLhH7chcVwg8OQmmd5wYFzjn7Tg3/NfdFZnLOP0HSOsoZ02o2haoS8faFzjMOLk2WEwn96poHBknmViNpXecaV2XCEvoZ3zJKte4HagapVheyTu2KN3IN0s4C/fI6Qfr9lfIx7y16CwnZrzaTCbI3QjbRoheGIoHiEtn18nJfEb4qQfr9aeqWDwX+Ql4eI0YTFcI/fhr9ei8+HtGqH44huqobwkJK9jN5lf7GBuWyPkXxvvoCLdX3MhG5HV3eErm2IyZmEppLMkYCTk7Rkj7mA33qPpoN935C7dnXafqdgjtGEx2mT14CCw37FjI6nhMdgg6SE2GuAu4lz3Yq/dojDf5tgfr6HnXR/poGCuYPSpKWfhspWlKWQznqRlpaGuYS7dXzejKVlg9uSuWN3131rq4vUZ4LEktlhfr58w3uRpYZ2xIWjhHvefr5Zh96Cw2WGxHx8nYG/Z3ude8Jaer2A3W6nsntpyG+lb26/faZVbsNssWBrzW5ks3PabWm3bNVYcbpy4G5uxnBq4XTFcXPGdKNJcsJ8pWJs42xkxXDgYW7GcMJVbp1qwG9snWZgqWhNOjlXaWYuIiMgJB8gICEjKyQZIBkaGhkaHCYiHB0gHBscIRkfKCEcGxsiGx8gVnpeV19pYV9VOjYoLzEpKCIVCQUCAQEAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "salt-lanterns": {
    "seconds": 223.3861,
    "wave": "ODErKzxAQj0zOTUwNi4yNy0xLkI1MzQ2NDg4NTo/QEQ5NDI3RUk+QjwzPDc1RUs6Mj5HQDlCQ0M6Ojo4P0BBREBBSz9KPzE3Pjw9MDM9ODVIP0RBPDg6Nzcup3BtbWt0iH6VY2Wmd0FQnnlna4NmOqV6bouAfn+AhWVwl6RYrHhzdnJ0bkA1vHt3eHNudnlksYikW09bfG11jHxSRIN9dpedcnqAr3FnsFc4xn2veIRrWkHRdnGUgHl8fc1ibK1yNWyzkG15jndHz291k3Z+gH54Vm27bkbKc4GMfG9VSb5vc5CAhYKDhk+xyHY9dKR8c8p6YD09W0tjxHF2hsZ1cathvMlvgHdva0uAyYmUjYWAg4izeZGydWtNuIiYiIdRzqSVmqqOloiZeoTDlXrTgoiWin99S9KAfo+JkJKAiHm9v3BaW5SBdJ2PZkqciKubzoWUosGAktJk1YRyo396d1PehYOZnoqIjbx4icKIW3G+lHqBfl9J14WUjoyIjIhpi7+mataMh6qFiXdR4Il6l4afj5CDgLLCb2J4pn+CsopDTm1gcG/ugn+D9X69ll/WdYSQfXNHi9eEjZqKkZOYvHaWxnR6Xs6Dj4WGUu6ajp2hjZWMg1ya5HfYo3qEiISDVduZfYeOk5OUiYPF1WZdaqCEc6uOSkKghpmMnJGVkJ954Zxn2XaQlY9uXT3WfYKLjYSGkq2CvKFsaGWyhIaGeEnblIWXkYiJknWBsq9i2HyJpYZ/W1Dec3uUhYiDg367p8NremqXiKeRdk1iYWZftXmCes18badWqn9xaW5mV2tud2JwbmxpZFxNW0xMNjhYVVphUSxSVk1YWFVaVExGTVFIWl9NTEhGMDdXT1Nqa2RhWVRSTVJMQFtkT2leTkJjV1ZfWVdZWTdZWlNNXVdZYFBTODRfaGNkWmBoY0JoXE8xLlteV11aTzN7XF5pa2ZaVy5UTUk9cl5dWF5OOmRyYV5hb25kaEdZWUo6PHVtaWlnQEBOPT2CcG17cGdlYFZ9amNlamY7QbpzgIBzbnmugW2ra0JhpXZzd5c8v4l9o4yAiYaBZILMdcd5fHt1b1k4y314j3R4fH9joMeaYGudhXaYfk5MpIGrlrJwiMh0fMBp26GBhICAXEvXj3WOl4OLjMuHuKBscL6Tf4CQVlLuhamXjIOUh2OFxmnWsoWikX9eUdd4f4yTl3+Lca6wkmdponyIuoFNY3ViZ8zEh4nJhn3Aa91/fI+DdliT1Iqdi5WTip+NoLNzVHvEjY+No2nlmJeeoJSVkYCIvL5y04iFjol4c1bdgYWQiY2OkoGtxndLd6aAga+LTaOUkKqlmoSXw1+DwG3mgYyZhHdUQeJzf4qcl5SRwo28sHRtwZ+Bho10Ud+lqqKKiYqUgaK/j1TbdJaLhH1dSeeCl4OLjYqAiKixe1R/ooOJqZlmZGtceWXBhJDmq4XFg1DzdZSHgXp7kOKLnZKkjZKwlo7Hm3OZ0p+MiY91UNaZuLSimJaTiZDioHHWhoibloZhQ914fpSEj4iKkqSqtWBsXqR8sJR5SJiVlrW0loeNwIKGwm1V54eeiYRtSzDidpeXlYKEjrl9kLF0ZWqtfX17kUPQlIWahn59h3tugb+MUsh7j5R8c3dG05B1lnKKgYaGhJy8j0Zrk4R9mnhyRkVsWG9TrYN6hNFurpNevYNxZWhlT3tajnV2d4V4dG5wbmpaWSMhcGNfZWBWIHd8bWtycW1wbTFcT0lGb2tfYWRlXSwsODYtMjg+Rzg1MDs1LSszLiQtKyUrLy47OC4pLzQ0ODgpJSgfKiMzMi0kJCQkH2JvV1BYVFhXUlBPTU1OVVBKNTQrKR8qLS0pLh4oLiwyLSUgFQsKCAcHBwgHAwMDAwMDAwMDAQEBAQEBAQEBAAAAAAAAAAAA"
  }
};
