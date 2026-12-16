// Exercises the actual JUCE gesture handlers offscreen. No keyboard, pointer,
// hardware audio device or plug-in editor is opened by this benchmark.
#include "PianoRollComponent.h"
#include "PatternNoteAction.h"
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
namespace aims
{
struct PianoRollChecks
{
    using Mode=PianoRollComponent::PencilDrawMode;
    static void check(bool ok, const char* text)
    {
        if (!ok) throw std::runtime_error(text);
    }
    static double now(){return juce::Time::getMillisecondCounterHiRes();}
    static juce::MouseEvent event(PianoRollComponent& roll,float x,float y,bool drag)
    {
        return {juce::Desktop::getInstance().getMainMouseSource(),{x,y},
            juce::ModifierKeys(juce::ModifierKeys::leftButtonModifier),1,0,0,0,0,
            &roll,&roll,juce::Time(1000),{57.f,80.f},juce::Time(1000),1,drag};
    }
    static void checkGestures(PianoRollComponent::SurfaceMode surface)
    {
        ProjectState song;
        song.tracks.resize(3);
        song.quantizeDiv=32;
        song.quantizeTriplet=false;
        song.timing.amount=75;
        auto& pattern=song.midiPatterns.emplace_back();
        pattern.id="chords";
        pattern.lengthTicks=1920;
        pattern.notes={{0,48,64,70},{0,42,60,70},{61,42,65,70},{120,50,67,70},{180,40,66,70}};
        for(int tr : {0,1,0})
        {
            auto& clip=song.midiSections.emplace_back();
            clip.startTick=(int)song.midiSections.size()*1920+60;
            clip.trackIndex=tr;
            clip.patternId=pattern.id;
            clip.lengthTicks=1920;
        }
        song.recalculateTimeFields();
        int selected=0, commits=0, callbacks=0, previews=0;
        juce::UndoManager history;
        PianoRollComponent roll([&]() -> const ProjectState& {return song;},[]{return 0;},[&]{return selected;},
            [](const ProjectState&,bool,const juce::String&){check(false,"Unexpected whole-project edit");});
        roll.patternEdit=[&](const MidiPattern& next,const juce::String& title)
        {
            ++commits;
            history.beginNewTransaction(title);
            check(history.perform(new PatternNoteAction(song,pattern,next,
                [&](const juce::Array<int>& tracks,bool velocity)
                {
                    check(velocity && tracks.size()==2 && tracks.contains(0) && tracks.contains(1),"Wrong linked tracks");
                    ++callbacks;
                }),title),"Velocity action");
        };
        mutagen::VelocityPreview preview;
        roll.velocityStrokeChanged=[&](PianoRollComponent* editor)
        {
            if(editor)
            {
                const auto* edits=editor->velocityStrokePattern();
                check(edits!=nullptr,"No preview during drag");
                preview.publish(velocityChanges(song,*edits));
                ++previews;
            }
            else preview.publish({});
            preview.beginBlock();
        };
        roll.setSurfaceMode(surface);
        roll.setHorizontalZoom(72.);
        roll.setToolMode(EditorToolMode::pencil);
        const auto at=[&](int cell,int value,bool drag=true)
        {
            return event(roll,roll.tickToX(cell*60)+1,roll.yForControllerValue(value),drag);
        };
        roll.pencilDrawMode=Mode::brush;
        roll.mouseDown(at(0,70,false));
        roll.mouseUp(at(0,70));
        check(!commits && !history.canUndo(),"No-op stroke created undo");
        roll.mouseDown(at(0,20,false));
        roll.mouseDrag(at(3,110));
        roll.mouseDrag(at(2,45));
        check(!commits && previews>=3 && pattern.notes[1].velocity==70,"Writes during preview");
        for(const auto& clip:song.midiSections)
            check(preview.velocity(clip.trackIndex,clip.startTick+61,clip.startTick+103,65,70)==50,
                  "Off-grid live velocity missing from linked clip");
        check(preview.velocity(2,1980,2028,64,70)==70,"Preview leaked to unrelated track");
        roll.mouseUp(at(2,45));
        check(preview.velocity(0,1980,2028,64,70)==70,"Stale preview after commit");
        check(commits==1 && callbacks==1 && pattern.notes[0].velocity==20 && pattern.notes[1].velocity==20
              && pattern.notes[2].velocity==50 && pattern.notes[3].velocity==45 && pattern.notes[4].velocity==110,
              "Reverse brush/chord interpolation");
        check(song.tracks[0].notes.size()==10 && song.tracks[0].notes.back().velocity==110
              && song.tracks[1].notes.back().velocity==110,"Linked placements");
        check(history.undo() && !history.canUndo() && callbacks==2 && pattern.notes[0].velocity==70
              && song.tracks[1].notes.back().velocity==70,"Whole gesture undo");
        check(history.redo() && callbacks==3 && song.tracks[0].notes.back().velocity==110,"Gesture redo");
        check(history.undo(),"Undo before next test");

        roll.pencilDrawMode=Mode::line;
        roll.mouseDown(at(3,120,false));
        roll.mouseDrag(at(0,10));
        roll.mouseDrag(at(1,40));
        roll.mouseUp(at(1,40));
        check(pattern.notes[0].velocity==70 && pattern.notes[2].velocity==40
              && pattern.notes[3].velocity==80 && pattern.notes[4].velocity==120,"Retracted reversed line");
        check(history.undo(),"Undo line");
        roll.mouseDown(at(2,5,false));
        roll.mouseDrag(at(2,121));
        roll.mouseUp(at(2,121));
        check(pattern.notes[3].velocity==121,"Same-cell vertical velocity drag");
        check(history.undo(),"Undo vertical edit");
        roll.pencilDrawMode=Mode::step;
        roll.mouseDown(at(0,14,false));
        roll.mouseDrag(at(3,120));
        roll.mouseDrag(at(0,70));
        roll.mouseUp(at(0,70));
        check(commits==3 && !history.canUndo(),"Reverted drag is a no-op");
        roll.mouseDown(at(0,20,false));
        selected=-1;
        roll.mouseUp(at(0,20));
        check(commits==3 && preview.velocity(0,1980,2028,64,70)==70,"Selection change must cancel preview");
    }

    static void checkNoteAndControllerEdits()
    {
        ProjectState song;
        song.tracks.resize(2);
        song.quantizeDiv=32;
        song.quantizeTriplet=false;
        song.timing.amount=62;
        auto& pattern=song.midiPatterns.emplace_back();
        pattern.id="steps";
        pattern.lengthTicks=1920*64;
        for(int i=0;i<1024;++i)pattern.notes.push_back({120*i,100,60+i%5,85,false});
        auto& clip=song.midiSections.emplace_back();
        clip.trackIndex=0;
        clip.startTick=480;
        clip.patternId=pattern.id;
        song.recalculateTimeFields();
        int edits=0,wholeWrites=0;
        PianoRollComponent roll([&]() -> const ProjectState& {return song;},[]{return 0;},[]{return 0;},
            [&](const ProjectState& state,bool undoable,const juce::String& action)
            {
                check(undoable && action.contains("Controller"),"Unexpected write on note gesture");
                song=state;
                ++wholeWrites;
            });
        roll.patternEdit=[&](const MidiPattern& notes,const juce::String&)
        {
            song.midiPatterns[0].notes=notes.notes;
            ++edits;
        };
        roll.setSurfaceMode(PianoRollComponent::SurfaceMode::full);
        roll.setHorizontalZoom(96.);
        roll.setToolMode(EditorToolMode::selection);
        check(roll.selectAllNotes(),"Select all");
        auto& notes=song.midiPatterns[0].notes;
        const auto first=roll.noteRect(notes[0]).getCentre();
        roll.mouseDown(event(roll,first.x,first.y,false));
        check(roll.selectedSnapshots.size()==1024,"Group drag selection");
        const auto t=now();
        for(int i=0;i<120;++i)
            roll.mouseDrag(event(roll,first.x+float(i),first.y-roll.cellHeight,true));
        const auto us=(now()-t)*1000./120.;
        roll.mouseUp(event(roll,first.x+119,first.y-roll.cellHeight,true));
        check(notes[0].pitch==61 && notes.back().pitch==64 && notes[0].startTick>0,"Group transpose");
        const auto tick=notes[0].startTick;
        check(roll.keyPressed(juce::KeyPress(juce::KeyPress::rightKey)) && notes[0].startTick==tick+60,"Nudge");
        check(roll.duplicateSelectedByGrid() && notes.size()==2048 && roll.deleteSelected()
              && notes.size()==1024 && edits==5 && !wholeWrites,"Local duplicate/delete");
        song.pianoRollVisiblePitchMax=72;
        song.pianoRollVisiblePitchMin=48;
        song.keyQuantizeScale="major";
        for(int root : {0,4,9})
        {
            song.keyQuantizeRoot=root;
            auto expected=visiblePitchesForProjectScale(song,48,72);
            check(roll.visiblePitches()==expected,"Stale scale");
            for(int pitch=48;pitch<=72;++pitch)
            {
                auto best=std::min_element(expected.begin(),expected.end(),[pitch](int a,int b)
                                           {return std::abs(a-pitch)<std::abs(b-pitch);});
                check(roll.nearestVisibleRowForPitch(pitch)==int(best-expected.begin()),"Nearest scale row");
            }
        }
        std::cout<<"1024-note group drag mean: "<<us<<" us. Nudge, duplicate, delete and scale changes passed"<<std::endl;
        roll.setSurfaceMode(PianoRollComponent::SurfaceMode::controllerOnly);
        roll.setToolMode(EditorToolMode::pencil);
        roll.pencilDrawMode=Mode::brush;
        for(bool cc : {true,false})
        {
            roll.selectedControllerTarget=cc ? defaultMidiControllerTargets()[0] : juce::String(kAutomationTargetPan);
            const auto a=event(roll,roll.tickToX(0)+1,110,false);
            const auto b=event(roll,roll.tickToX(240)+1,40,true);
            const auto c=event(roll,roll.tickToX(120)+1,80,true);
            roll.mouseDown(a);
            roll.mouseDrag(b);
            roll.mouseDrag(c);
            check(roll.singlePatternGesture && roll.currentControllerLane()->points.size()==5,
                  "Missing controller preview");
            check(wholeWrites==int(!cc),"Wrote while dragging");
            roll.mouseUp(c);
            const auto* lane=roll.currentControllerLane();
            check(lane && lane->points.size()==5 && lane->points[0].tick==(cc?0:480)
                  && lane->points[4].tick==(cc?240:720),"Controller time origin");
        }
        check(wholeWrites==2,"Controller commit count");
        std::cout<<"MIDI CC and track automation strokes passed"<<std::endl;
    }

    static void run(const juce::File& file)
    {
        ProjectFileData loaded;
        if (file.existsAsFile())
            check(loadProjectFile(file,loaded).wasOk(),"Test project");
        auto& project=loaded.project;
        if (project.tracks.empty()) project.tracks.resize(24);
        if (project.midiPatterns.empty())
        {
            for(int k=0;k<520;++k)
            {
                auto& p=project.midiPatterns.emplace_back();
                p.id="test-"+juce::String(k);
                for(int n=0;n<32;++n)p.notes.push_back({n*60,40,45+n%12,80});
                auto& s=project.midiSections.emplace_back();
                s.trackIndex=k%24;s.startTick=k/24*1920;s.patternId=p.id;
            }
        }
        // A known pattern at the end of a real arrangement exercises both
        // normalised editor lookup and velocity-only commits.
        MidiPattern pattern;
        pattern.id="velocity-test";
        pattern.lengthTicks=32*1920;
        for (int i=0;i<1024;++i) pattern.notes.push_back({i*60,48,48+i%12,70});
        project.midiPatterns.push_back(pattern);
        MidiSection clip;
        clip.trackIndex=0;
        clip.patternId=pattern.id;
        clip.lengthTicks=pattern.lengthTicks;
        project.midiSections.push_back(clip);
        project.quantizeDiv=32;
        project.quantizeTriplet=false;
        project.timing={};
        project.recalculateTimeFields();
        const int selected=(int)project.midiSections.size()-1;
        std::cout<<"Session: "<<project.tracks.size()<<" tracks, "<<project.midiPatterns.size()<<" patterns"<<std::endl;
        for(auto mode : {Mode::step,Mode::brush,Mode::line})
        {
            int wholeWrites=0,edits=0;
            juce::UndoManager history;
            PianoRollComponent roll([&]() -> const ProjectState& {return project;},
                []{return 0;},[&]{return selected;},
                [&](const ProjectState&,bool,const juce::String&){++wholeWrites;});
            roll.patternEdit=[&](const MidiPattern& next,const juce::String& title)
            {
                check(next.id==pattern.id && next.notes.size()==1024,"Unexpected pattern");
                check(title.isNotEmpty() && next.notes[0].velocity!=70,"Missing velocity change");
                ++edits;
                history.beginNewTransaction(title);
                check(history.perform(new PatternNoteAction(project,*findMidiPattern(project,next.id),next,
                    [](const juce::Array<int>& tracks,bool velocity)
                    {
                        check(velocity && tracks.size()==1,"Failed local commit");
                    }),title),"Could not record edit");
            };
            roll.setSurfaceMode(PianoRollComponent::SurfaceMode::controllerOnly);
            roll.setHorizontalZoom(48.);
            roll.setToolMode(EditorToolMode::pencil);
            roll.pencilDrawMode=mode;
            double start=now();
            roll.mouseDown(event(roll,57,80,false));
            const auto down=now()-start;
            std::vector<double> samples,painting;
            juce::Image image(juce::Image::ARGB,1040,160,true);
            for(int i=0;i<240;++i)
            {
                start=now();
                roll.mouseDrag(event(roll,57+i*4.f,84+46.f*std::sin(i*.16f),true));
                samples.push_back(now()-start);
                if (i%8==0)
                {
                    start=now();
                    juce::Graphics g(image);
                    roll.paint(g);
                    painting.push_back(now()-start);
                }
            }
            check(!wholeWrites && !edits,"Drag wrote project state");
            const bool local=roll.singlePatternGesture;
            check(local,"Velocity preview copied the entire project");
            start=now();
            roll.mouseUp(event(roll,1013,100,true));
            const auto up=now()-start;
            check(!wholeWrites && edits==1,"Must commit a single local edit");
            start=now();
            check(history.undo() && !history.canUndo() && findMidiPattern(project,pattern.id)->notes[0].velocity==70,
                  "Undo should restore the original session");
            const auto rollback=now()-start;
            std::sort(samples.begin(),samples.end());
            std::sort(painting.begin(),painting.end());
            std::cout<<"Mode "<<int(mode)<<" local="<<local<<" down="<<down<<" ms, drag p50="<<samples[120]
                     <<" p95="<<samples[228]<<" max="<<samples.back()<<" paint p95="<<painting[28]
                     <<" commit="<<up<<" undo="<<rollback<<" ms"<<std::endl;
        }
        checkGestures(PianoRollComponent::SurfaceMode::controllerOnly);
        checkGestures(PianoRollComponent::SurfaceMode::full);
        checkNoteAndControllerEdits();
        std::cout<<"Split and combined velocity lanes, swung cells, reverse brush, chords, no-ops, linked clips, undo and redo passed"<<std::endl;
    }
};
}
void checkEditing(const juce::File& file) { aims::PianoRollChecks::run(file); }
