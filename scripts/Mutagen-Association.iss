; A project must be passed as one argument, even if its path contains spaces.
; Never edit Windows' protected UserChoice data. Preserve other .aims handlers.
[Registry]
Root: HKA; Subkey: "Software\Classes\Mutagen.Project"; ValueType: string; ValueName: ""; ValueData: "Mutagen project"; Check: RegisterInstall
Root: HKA; Subkey: "Software\Classes\Mutagen.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\Mutagen.exe"",0"; Check: RegisterInstall
Root: HKA; Subkey: "Software\Classes\Mutagen.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\Mutagen.exe"" --fit-song --project ""%1"""; Check: RegisterInstall
Root: HKA; Subkey: "Software\Classes\.aims"; ValueType: string; ValueName: ""; ValueData: "Mutagen.Project"; Flags: createvalueifdoesntexist; Check: RegisterInstall
Root: HKA; Subkey: "Software\Classes\.aims\OpenWithProgids"; ValueType: string; ValueName: "Mutagen.Project"; ValueData: ""; Check: RegisterInstall
Root: HKA; Subkey: "Software\Mutagen\Capabilities"; ValueType: string; ValueName: "ApplicationName"; ValueData: "Mutagen"; Check: RegisterInstall
Root: HKA; Subkey: "Software\Mutagen\Capabilities"; ValueType: string; ValueName: "ApplicationDescription"; ValueData: "Edit and play Mutagen music projects."; Check: RegisterInstall
Root: HKA; Subkey: "Software\Mutagen\Capabilities"; ValueType: string; ValueName: "ApplicationIcon"; ValueData: """{app}\Mutagen.exe"",0"; Check: RegisterInstall
Root: HKA; Subkey: "Software\Mutagen\Capabilities\FileAssociations"; ValueType: string; ValueName: ".aims"; ValueData: "Mutagen.Project"; Check: RegisterInstall
Root: HKA; Subkey: "Software\RegisteredApplications"; ValueType: string; ValueName: "Mutagen"; ValueData: "Software\Mutagen\Capabilities"; Check: RegisterInstall

[Code]
function RegisterInstall: Boolean;
begin
  Result := ExpandConstant('{param:CHECK|0}') <> '1';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Value: String;
begin
  if CurUninstallStep <> usUninstall then Exit;
  { A later installation or a portable registration may now own the handler. }
  if not RegQueryStringValue(HKA, 'Software\Classes\Mutagen.Project\shell\open\command', '', Value) then Exit;
  if CompareText(Value, ExpandConstant('"{app}\Mutagen.exe" --fit-song --project "%1"')) <> 0 then Exit;
  if RegQueryStringValue(HKA, 'Software\Classes\.aims', '', Value) and
     (CompareText(Value, 'Mutagen.Project') = 0) then
    RegDeleteValue(HKA, 'Software\Classes\.aims', '');
  RegDeleteValue(HKA, 'Software\Classes\.aims\OpenWithProgids', 'Mutagen.Project');
  RegDeleteKeyIfEmpty(HKA, 'Software\Classes\.aims\OpenWithProgids');
  RegDeleteKeyIfEmpty(HKA, 'Software\Classes\.aims');
  RegDeleteKeyIncludingSubkeys(HKA, 'Software\Classes\Mutagen.Project');
  if RegQueryStringValue(HKA, 'Software\RegisteredApplications', 'Mutagen', Value) and
     (CompareText(Value, 'Software\Mutagen\Capabilities') = 0) then
    RegDeleteValue(HKA, 'Software\RegisteredApplications', 'Mutagen');
  RegDeleteKeyIncludingSubkeys(HKA, 'Software\Mutagen\Capabilities');
  RegDeleteKeyIfEmpty(HKA, 'Software\Mutagen');
end;
