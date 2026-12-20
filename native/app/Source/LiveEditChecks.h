// Included after the private window types are complete. Run the same
// message-thread actions as the desktop app, with no device, session file,
// external MIDI or visible windows. Only the requested report is written.
int StudioShellComponent::verifyLiveEdits(const juce::File& project, const juce::File& report)
{
    if (!project.existsAsFile() || report.exists()) return 2;
    juce::FileOutputStream log(report);
    if (!log.openedOk()) return 2;
    auto mark = [&](auto text) { log << text << "\n"; log.flush(); };
    mark("Loading offline mixer");
    auto shell = std::make_unique<StudioShellComponent>(true);
    auto& host = shell->nativeVstHost;
    if (host.ensureCreated(48000,512).failed()) return 3;
    auto run = [&](const char* name, auto action)
    {
        const auto start=juce::Time::getMillisecondCounterHiRes();
        action();
        const auto ms=juce::Time::getMillisecondCounterHiRes()-start;
        mark(juce::String(name)+" "+juce::String(ms,3)+" ms");
    };
    auto result = juce::Result::ok();
    run("load", [&] { result = shell->openProjectFile(project); });
    auto& song=shell->documentState.project;
    if (result.failed() || !shell->audioEngineStateValid || song.tracks.empty()) return 4;
    int index=0;
    size_t points=0, most=0;
    for (size_t i=0; i<song.tracks.size(); ++i)
    {
        size_t count=0;
        for (const auto& lane:song.tracks[i].automationLanes) count+=lane.points.size();
        if (count>most) { most=count; index=int(i); }
        points+=count;
    }
    mark(juce::String(int(song.tracks.size()))+" tracks, "+juce::String(int(points))+" automation points");
    const auto loop=song.loopEnabled, click=song.metronomeEnabled;
    const auto bpm=song.bpm;
    const int end=song.tracks[size_t(index)].vstFxChain.size();
    run("play", [&]{ shell->playFullProjectThroughNativeEngine(); });
    float l[512],r[512];
    const auto audio = [&]
    {
        if (host.renderBridgeBlock(l,r,512).failed()) return false;
        for (int k=0; k<512; ++k)
            if (!std::isfinite(l[k]) || !std::isfinite(r[k])) return false;
        return shell->audioEngineStateValid && !shell->audioEngineStateDirty;
    };
    auto frame = [&]
    {
        NativeVstHostSession::TransportSnapshot snapshot;
        return host.queryTransportSnapshot(snapshot,false).wasOk() && snapshot.audioEngineRunning
            ? snapshot.audioEnginePositionFrame : int64_t(-1);
    };
    if (!shell->projectPreviewRunning || !audio()) return 5;
    run("add", [&]{ shell->addTrackEffectFromReference(index,"AI Delay"); });
    if (song.tracks[size_t(index)].vstFxChain.size()!=end+1 || !audio()) return 6;
    run("bypass", [&]{ shell->setTrackEffectSlotBypassed(index,end,true); });
    if (!song.tracks[size_t(index)].vstFxSlotBypassed[size_t(end)] || !audio()) return 7;
    run("enable", [&]{ shell->setTrackEffectSlotBypassed(index,end,false); });
    run("remove", [&]{ shell->removeTrackEffectFromTrack(index,end); });
    if (song.tracks[size_t(index)].vstFxChain.size()!=end || !audio()) return 8;
    run("undo", [&]{ shell->undo(); });
    if (song.tracks[size_t(index)].vstFxChain.size()!=end+1 || !audio()) return 9;
    run("redo", [&]{ shell->redo(); });
    if (song.tracks[size_t(index)].vstFxChain.size()!=end || !audio()) return 10;
    run("duplicate", [&]{
        shell->addTrackEffectFromReference(index,"AI Delay");
        shell->addTrackEffectFromReference(index,"AI Delay");
        shell->setTrackEffectSlotBypassed(index,end+1,true);
        shell->removeTrackEffectFromTrack(index,end);
    });
    if (song.tracks[size_t(index)].vstFxChain.size()!=end+1 ||
        !song.tracks[size_t(index)].vstFxSlotBypassed[size_t(end)] || !audio()) return 13;
    ProjectState master;
    master.masterFxChain = song.masterFxChain;
    master.masterFxParameters = song.masterFxParameters;
    master.masterFxSlotBypassed = song.masterFxSlotBypassed;
    master.masterFxBypassed = song.masterFxBypassed;
    const int last = master.masterFxChain.size();
    const auto dynamics = song.getMasterSettings();
    master.masterFxChain.add(song.tracks[size_t(index)].vstFxChain[end]);
    master.masterFxSlotBypassed.resize(size_t(last+1),false);
    insertSettings::initialise(master.masterFxParameters,master.masterFxChain,last);
    run("master-add", [&]{ shell->applyProjectStateEdit(master,"Add Master FX"); });
    if (song.masterFxChain.size()!=last+1 || !audio()) return 14;
    master.masterFxSlotBypassed[size_t(last)] = true;
    run("master-slot", [&]{ shell->applyProjectStateEdit(master,"Toggle Master FX Slot Bypass"); });
    if (!song.masterFxSlotBypassed[size_t(last)] || !audio()) return 15;
    master.masterFxBypassed = !master.masterFxBypassed;
    run("master-chain", [&]{ shell->applyProjectStateEdit(master,"Toggle Master FX Bypass"); });
    if (song.masterFxBypassed != master.masterFxBypassed || !audio()) return 16;
    shell->undo();
    if (!(dynamics == song.getMasterSettings())) return 17;
    master.masterFxChain.remove(last);
    master.masterFxSlotBypassed.resize(size_t(last));
    run("master-remove", [&]{ shell->applyProjectStateEdit(master,"Remove Master FX"); });
    shell->removeTrackEffectFromTrack(index,end);
    if (song.masterFxChain.size()!=last || !audio()) return 18;
    // Invoke the strip controls themselves, including the final-row button
    // that removes its own component. JUCE dispatches the toggle synchronously.
    const auto control=[&](int channel,const juce::String& tooltip)
    {
        juce::Button* button=nullptr;
        if (auto* strip=shell->mixerComponent->getChildComponent(channel+1))
            for (auto* child:strip->getChildren())
                if (auto* candidate=dynamic_cast<juce::Button*>(child))
                    if (candidate->getTooltip()==tooltip) button=candidate;
        return button;
    };
    shell->addTrackEffectFromReference(index,"AI Delay");
    auto* slotButton=control(index,"Bypass FX");
    auto* chainButton=control(index,"Bypass all inserts");
    auto* removeButton=control(index,"Remove FX");
    if (!slotButton || !chainButton || !removeButton) return 24;
    run("button-slot", [&]{ slotButton->setToggleState(true,juce::sendNotificationSync); });
    if (!song.tracks[size_t(index)].vstFxSlotBypassed[size_t(end)] || !audio()) return 25;
    const bool chainWasOff=song.tracks[size_t(index)].vstFxBypassed;
    run("button-chain", [&]{ chainButton->setToggleState(!chainWasOff,juce::sendNotificationSync); });
    if (song.tracks[size_t(index)].vstFxBypassed==chainWasOff || !audio()) return 26;
    shell->undo();
    const auto remove=removeButton->onClick;
    run("button-remove", [&]{ remove(); });
    if (song.tracks[size_t(index)].vstFxChain.size()!=end || !audio()) return 27;
    const auto before = frame();
    run("loop", [&]{ shell->loopToggle.setToggleState(!loop,juce::sendNotificationSync); });
    run("metronome", [&]{ shell->metronomeToggle.setToggleState(!click,juce::sendNotificationSync); });
    if (!audio() || before < 0 || frame() != before + 512) return 19;
    const auto markers = song.tempoMarkers;
    run("tempo", [&]{ shell->setTransportTempo(bpm==120?121:120); });
    if (!audio()) return 20;
    run("undo-tempo", [&]{ shell->undo(); });
    if (song.bpm!=bpm || !sameTempoMarkers(markers,song.tempoMarkers) || !audio()) return 21;
    shell->redo();
    run("arm", [&]{ shell->setTransportRecordEnabled(true); });
    run("disarm", [&]{ shell->setTransportRecordEnabled(false); });
    if (song.loopEnabled==loop || song.metronomeEnabled==click || song.bpm==bpm || !audio()) return 11;
    const int meter=song.timeSigNumerator;
    run("meter", [&]{ shell->timeSignatureNumeratorBox.setSelectedId(meter==3?4:3,juce::sendNotificationSync); });
    if (song.timeSigNumerator==meter || !audio()) return 28;
    shell->undo();
    if (song.timeSigNumerator!=meter || !audio()) return 29;
    run("seek", [&]{ shell->setTransportPlayheadTick(song.leftLocatorTick+480); });
    run("stop", [&]{ shell->stopRackPreview(); });
    run("stopped-add", [&]{ shell->addTrackEffectFromReference(index,"AI Delay"); });
    run("stopped-loop", [&]{ shell->setTransportLoopEnabled(loop); });
    shell->setTransportMetronomeEnabled(click);
    if (song.loopEnabled!=loop || song.metronomeEnabled!=click || shell->audioEngineStateDirty) return 30;
    run("restart", [&]{ shell->playFullProjectThroughNativeEngine(); });
    if (!shell->projectPreviewRunning || !audio()) return 12;
    shell->stopRackPreview();
    for (int i=0; i<int(song.tracks.size()); ++i)
    {
        if (song.tracks[size_t(i)].notes.empty()) continue;
        shell->setSelectedTrackIndex(i);
        run("audition", [&]{ shell->playSelectedTrackThroughRack(); });
        if (!shell->rackPreviewRunning || !audio()) return 22;
        run("return-to-mix", [&]{ shell->playFullProjectThroughNativeEngine(); });
        if (!shell->projectPreviewRunning || shell->rackPreviewRunning || !audio()) return 23;
        shell->stopRackPreview();
        break;
    }
    mark("Passed");
    return 0;
}
